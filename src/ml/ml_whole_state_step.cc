/*
 * ml_whole_state_step.cc
 *
 * Synchronized full-box whole-state macro-stepper (K in {1, 2, 4, 8}):
 *  - Portable GPU + host-fallback read-only native bin pass with fail-closed parity gate
 *  - Zero compile-time physics refusals: complete rollback checkpoints cover P, CellP, All,
 *    and external module buffers (TURB_DRIVING, CHIMES, HYDRO_PSEUDOSPECTRAL, KETJU,
 *    GALSF_RESOLVEDISM_RECORDS, OUTPUT_MASS_METAL_ENERGY_LEDGER) with safe capacity growth
 *  - Global-uniqueness 40-byte WsCaptureKey (identity-only uniqueness) + RAM-checked
 *    MPI_Alltoallv post-Hermite harvest + uniform forward-replay preimage -> Engine 1
 *  - Pre-move GPU SO(3)-equivariant residual evaluation in 64k tiles + collective OOD vote ->
 *    Item-1 conserved & ml_state::predicted_partner updates (Pos, Vel, InternalEnergy, B;
 *    unlearned auxiliary fields evolve natively at the macro step size) + forced endpoint walk ->
 *    canonical momentum projection, conservation check, exponential rejection back-off,
 *    and aggregate + local-particle-sample audit comparison against pure-native replay
 */
#include <mpi.h>
#include <Kokkos_Core.hpp>
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"

#ifdef ML_NEURAL_POTENTIAL

#include "ml_whole_state_step.h"
#include "ml_neural_pot_rollout.h"
#ifndef ML_ANY_GRAVITY_ACTIVE
#error "ML_ANY_GRAVITY_ACTIVE must be defined by ml_neural_pot_rollout.h"
#endif
#include "ml_engine.h"
#include "ml_engine_schema_dag.h"
#include "ml_state_registry.h"
#include "ml_deploy_engine.h"
#include "ml_op_cooling.h"
#include "../core/kick_functions.h"
#include "../core/drift_particle_functions.h"
#include "../core/predict_functions.h"
#include "../core/timestep_functions.h"
#include "../core/timestep_assign_helper.h"
#include "../core/boris_coriolis_helper.h"
#include "../gravity/analytic_gravity_point.h"
#if defined(SINGLE_STAR_TIMESTEPPING) && (SINGLE_STAR_TIMESTEPPING > 0)
#include "../gravity/binary_functions.h"
#endif
#include "../mesh/gpu_neighbor_list.h"
#include "../mesh/source_reach_map.h"
#include "../system/gpu_particles_arena.h"
#include "../gravity/forcetree.h"
#include "../gravity/let_data.h"

#ifdef ML_SUPERSTEP
#include "ml_superstep.h"
#endif
#ifdef GRAVITY_DEEP_ORBIT
#include "deep_orbit.h"
#endif
#ifdef GRAVITY_FEWBODY_MULTIPLES
#include "../gravity/fewbody_multiples.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <type_traits>
#include <unistd.h>
#include <vector>

namespace {

static_assert(std::is_trivially_copyable_v<struct global_data_all_processes>,
              "global_data_all_processes must be trivially copyable for rollback checkpointing");

static constexpr bool kWsExecIsDevice =
    !std::is_same_v<Kokkos::DefaultExecutionSpace::memory_space, Kokkos::HostSpace>;

static constexpr int WS_NK_ALL = 5; /* unified L0 window slots: K in {1, 2, 4, 8, 16} */
static constexpr int WS_NK_TOP = 4; /* top-bin operators: K in {2, 4, 8, 16} (k=1..4 -> slot 0..3) */
static constexpr int WS_NK_SUB = 3; /* sub-bin operators: K in {1, 2, 4}     (k=0..2 -> slot 0..2) */
static constexpr int WS_K_LIST[WS_NK_ALL] = {1, 2, 4, 8, 16};
static constexpr int WS_NL1 = 5;    /* Level-1 hierarchical sub-window horizons: S in {2, 4, 8, 16, 32} */
static constexpr int WS_L1_S_LIST[WS_NL1] = {2, 4, 8, 16, 32};
static constexpr int WS_NVEC = 4;
static constexpr int WS_IN_DIM = 40;
static constexpr int WS_N_CLASSES = 2;  /* 0 = collisionless (Type!=0), 1 = gas (Type==0) */
static constexpr int WS_N_OPS_L0 = 4;   /* 0=top_cl, 1=top_gas, 2=sub_cl, 3=sub_gas */
static constexpr int WS_N_L1_REGIMES = 3; /* 0=fallback linear, 1=direct gravity, 2=multipole/mixed gravity */
static constexpr int WS_N_OPS_L1 = WS_N_L1_REGIMES * WS_N_CLASSES; /* 4..9: base, gdir, gmult x (cl, gas) */
static constexpr int WS_OP_L1_POT = WS_N_OPS_L0 + WS_N_OPS_L1;     /* 10: Head::Potential residual */
static constexpr int WS_N_OPS = WS_OP_L1_POT + 1; /* 11 ops; 14 + 30 + 1 = 45 slots (+2 cool = 47 <= 48) */
static constexpr long long WS_L1_POT_N_TARGET = 4096LL;
static constexpr int WS_OUT_DIM_CL = 8; /* 4 (dx) + 4 (dv) */
#ifdef MAGNETIC
static constexpr int WS_OUT_DIM_GAS = 13; /* 4 (dx) + 4 (dv) + 1 (dxi) + 4 (dB) */
#else
static constexpr int WS_OUT_DIM_GAS = 9;  /* 4 (dx) + 4 (dv) + 1 (dxi) */
#endif
static constexpr int WS_OUT_DIM = WS_OUT_DIM_GAS; /* max output dim across classes */
static constexpr int WS_H_DIM = 128;
static constexpr int WS_N_STRATA_CLASS = 8; /* 8 fixed log2(dti_top/dti_i) depth buckets [0..7] */
static constexpr int WS_N_STRATA_L1    = 7; /* 7 fixed log2(dti_l1/dti_i) sub-window depth buckets [0..6] */
static constexpr int WS_N_STRATA = WS_N_CLASSES * WS_N_STRATA_CLASS; /* 16 total strata */
static constexpr int WS_L1_MAX_PROV_GROUPS = 32;
static constexpr int WS_L1_PROV_PER_GROUP  = 32;
static constexpr uint8_t WS_OWN_NONE    = 0u;
static constexpr uint8_t WS_OWN_ACTIVE  = 1u;
static constexpr uint8_t WS_OWN_RETIRED = 2u;
static constexpr uint64_t WS_GLOB_CAP = 16384ULL;
static constexpr int WS_TILE_N = 65536;
static constexpr double WS_EPS_R = 1.0e-6;
static constexpr double WS_TIKHONOV_LAM = 1.0e-5;
static constexpr double WS_ASINH_S = 1.0; /* smooth target compression scale matching OutputGateSpec::asinh_s */

static inline bool ws_can_run_gpu_inplace(int n)
{
    return kWsExecIsDevice && (n > 0) && (P != nullptr) &&
           (gizmo_particle_storage_is_device_resident() != 0) &&
           Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_SHARED_SPACE>::accessible;
}

/* Over-alignment-safe Device/Shared buffer with byte-identical host std::vector<T> fallback.
 * Uses Kokkos::kokkos_malloc<GIZMO_KOKKOS_SHARED_SPACE> when device headroom permits so both
 * GPU kernels and O(n_moved) host rearrange hooks access the same backing without H2D/D2H copies. */
template <typename T>
struct WsBuf {
    T     *dev_ptr      = nullptr;
    size_t dev_cap      = 0;
    size_t cur_size     = 0;
    bool   use_dev      = false;
    bool   dev_declined = false;
    std::vector<T> host_vec;

    T *data()             { return use_dev ? dev_ptr : (host_vec.empty() ? nullptr : host_vec.data()); }
    const T *data() const { return use_dev ? dev_ptr : (host_vec.empty() ? nullptr : host_vec.data()); }
    size_t size() const     { return cur_size; }
    size_t capacity() const { return use_dev ? dev_cap : host_vec.capacity(); }
    bool is_shared() const  { return use_dev && (dev_ptr != nullptr); }
    bool empty() const      { return cur_size == 0; }
    T &operator[](size_t i)             { return data()[i]; }
    const T &operator[](size_t i) const { return data()[i]; }

    void clear() {
        cur_size = 0;
        if(!use_dev) { host_vec.clear(); }
    }
    void release() {
        if(dev_ptr) {
            Kokkos::DefaultExecutionSpace().fence("ws_buf_release");
            Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(dev_ptr);
            dev_ptr = nullptr;
            dev_cap = 0;
        }
        use_dev      = false;
        dev_declined = false;
        cur_size     = 0;
        std::vector<T>().swap(host_vec);
    }
    bool ensure_size(size_t n, bool want_shared) {
        if(n == 0) { cur_size = 0; if(!use_dev) { host_vec.clear(); } return true; }
        if(want_shared && kWsExecIsDevice && !dev_declined) {
            if(use_dev && dev_ptr && dev_cap >= n) {
                cur_size = n;
                return true;
            }
            const size_t alloc_n = (n > dev_cap) ? std::max(n, dev_cap + dev_cap / 8 + 64) : n;
            const size_t nbytes  = alloc_n * sizeof(T);
            if(gizmo_device_has_room(nbytes, 0.35)) {
                T *np = nullptr;
                try {
                    np = static_cast<T *>(Kokkos::kokkos_malloc<GIZMO_KOKKOS_SHARED_SPACE>("ml_ws_shared_buf", nbytes));
                } catch(...) {
                    np = nullptr;
                }
                if(np && (reinterpret_cast<uintptr_t>(np) % alignof(T)) == 0) {
                    if(dev_ptr) {
                        Kokkos::DefaultExecutionSpace().fence("ws_buf_grow");
                        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(dev_ptr);
                    }
                    std::vector<T>().swap(host_vec);
                    dev_ptr  = np;
                    dev_cap  = alloc_n;
                    cur_size = n;
                    use_dev  = true;
                    return true;
                }
                if(np) { Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(np); }
            }
            /* Latch host placement on decline so subsequent windows never re-trigger
             * gizmo_device_has_room() idle-pool trimming. */
            dev_declined = true;
        }
        if(dev_ptr) {
            Kokkos::DefaultExecutionSpace().fence("ws_buf_to_host");
            Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(dev_ptr);
            dev_ptr = nullptr;
            dev_cap = 0;
        }
        use_dev = false;
        try {
            host_vec.resize(n);
            cur_size = n;
            return true;
        } catch(...) {
            cur_size = 0;
            return false;
        }
    }
    bool assign_val(size_t n, const T &val, bool want_shared) {
        if(!ensure_size(n, want_shared)) { return false; }
        if(n == 0) { return true; }
        if(use_dev && kWsExecIsDevice) {
            T *p = dev_ptr;
            const T v = val;
            Kokkos::parallel_for("ws_buf_fill", Kokkos::RangePolicy<size_t>(0, n),
                KOKKOS_LAMBDA(const size_t i) { p[i] = v; });
            Kokkos::DefaultExecutionSpace().fence("ws_buf_fill_done");
        } else {
            std::fill(host_vec.begin(), host_vec.end(), val);
        }
        return true;
    }
    bool resize_preserve(size_t n, const T &fill_val, bool want_shared) {
        const size_t old_n = cur_size;
        if(n <= old_n) {
            cur_size = n;
            if(!use_dev) { host_vec.resize(n); }
            return true;
        }
        if(use_dev && dev_ptr && dev_cap >= n) {
            for(size_t i = old_n; i < n; ++i) { dev_ptr[i] = fill_val; }
            cur_size = n;
            return true;
        }
        if(want_shared && kWsExecIsDevice) {
            const size_t new_cap = std::max(n, old_n + old_n / 8 + 64);
            const size_t nbytes  = new_cap * sizeof(T);
            if(gizmo_device_has_room(nbytes, 0.5)) {
                T *np = nullptr;
                try {
                    np = static_cast<T *>(Kokkos::kokkos_malloc<GIZMO_KOKKOS_SHARED_SPACE>("ml_ws_shared_pres", nbytes));
                } catch(...) {
                    np = nullptr;
                }
                if(np && (reinterpret_cast<uintptr_t>(np) % alignof(T)) == 0) {
                    if(old_n > 0) { std::memcpy(np, data(), old_n * sizeof(T)); }
                    for(size_t i = old_n; i < n; ++i) { np[i] = fill_val; }
                    if(dev_ptr) {
                        Kokkos::DefaultExecutionSpace().fence("ws_buf_pres_grow");
                        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(dev_ptr);
                    }
                    std::vector<T>().swap(host_vec);
                    dev_ptr  = np;
                    dev_cap  = new_cap;
                    cur_size = n;
                    use_dev  = true;
                    return true;
                }
                if(np) { Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(np); }
            }
        }
        try {
            if(use_dev && dev_ptr) {
                host_vec.resize(n);
                if(old_n > 0) { std::memcpy(host_vec.data(), dev_ptr, old_n * sizeof(T)); }
                for(size_t i = old_n; i < n; ++i) { host_vec[i] = fill_val; }
                Kokkos::DefaultExecutionSpace().fence("ws_buf_pres_to_host");
                Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(dev_ptr);
                dev_ptr = nullptr;
                dev_cap = 0;
                use_dev = false;
            } else {
                host_vec.resize(n, fill_val);
            }
            cur_size = n;
            return true;
        } catch(...) {
            return false;
        }
    }
};

struct alignas(16) WsCopy16 { uint64_t a, b; };

static inline void ws_stream_copy_gpu(void *dst, const void *src, size_t nbytes)
{
    if(nbytes == 0 || !dst || !src) { return; }
    const uintptr_t mask = reinterpret_cast<uintptr_t>(dst) |
                           reinterpret_cast<uintptr_t>(src) |
                           static_cast<uintptr_t>(nbytes);
    if((mask & 15u) == 0u) {
        WsCopy16       *d16 = static_cast<WsCopy16 *>(dst);
        const WsCopy16 *s16 = static_cast<const WsCopy16 *>(src);
        Kokkos::parallel_for("ws_copy16", Kokkos::RangePolicy<size_t>(0, nbytes >> 4),
            KOKKOS_LAMBDA(const size_t i) { d16[i] = s16[i]; });
    } else if((mask & 7u) == 0u) {
        uint64_t       *d8 = static_cast<uint64_t *>(dst);
        const uint64_t *s8 = static_cast<const uint64_t *>(src);
        Kokkos::parallel_for("ws_copy8", Kokkos::RangePolicy<size_t>(0, nbytes >> 3),
            KOKKOS_LAMBDA(const size_t i) { d8[i] = s8[i]; });
    } else {
        unsigned char       *d1 = static_cast<unsigned char *>(dst);
        const unsigned char *s1 = static_cast<const unsigned char *>(src);
        Kokkos::parallel_for("ws_copy1", Kokkos::RangePolicy<size_t>(0, nbytes),
            KOKKOS_LAMBDA(const size_t i) { d1[i] = s1[i]; });
    }
}

struct WsKinReduce {
    double    d[18];
    long long c[7];
    KOKKOS_INLINE_FUNCTION WsKinReduce() {
        for(int k = 0; k < 18; ++k) { d[k] = 0.0; }
        for(int k = 0; k < 7;  ++k) { c[k] = 0; }
    }
    KOKKOS_INLINE_FUNCTION WsKinReduce &operator+=(const WsKinReduce &rhs) {
        for(int k = 0; k < 18; ++k) { d[k] += rhs.d[k]; }
        for(int k = 0; k < 7;  ++k) { c[k] += rhs.c[k]; }
        return *this;
    }
};

struct WsInvReduce {
    double v[9];
    KOKKOS_INLINE_FUNCTION WsInvReduce() {
        for(int k = 0; k < 9; ++k) { v[k] = 0.0; }
    }
    KOKKOS_INLINE_FUNCTION WsInvReduce &operator+=(const WsInvReduce &rhs) {
        for(int k = 0; k < 9; ++k) { v[k] += rhs.v[k]; }
        return *this;
    }
};

struct WsStrataReduce {
    uint64_t req;
    double   work[WS_N_STRATA];
    KOKKOS_INLINE_FUNCTION WsStrataReduce() : req(0ULL) {
        for(int k = 0; k < WS_N_STRATA; ++k) { work[k] = 0.0; }
    }
    KOKKOS_INLINE_FUNCTION WsStrataReduce &operator+=(const WsStrataReduce &rhs) {
        req |= rhs.req;
        for(int k = 0; k < WS_N_STRATA; ++k) { work[k] += rhs.work[k]; }
        return *this;
    }
};

struct WsClassifyReduce {
    long long n_op[WS_N_OPS_L0];
    int       all_prom;
    KOKKOS_INLINE_FUNCTION WsClassifyReduce() : all_prom(1) {
        for(int k = 0; k < WS_N_OPS_L0; ++k) { n_op[k] = 0; }
    }
    KOKKOS_INLINE_FUNCTION WsClassifyReduce &operator+=(const WsClassifyReduce &rhs) {
        for(int k = 0; k < WS_N_OPS_L0; ++k) { n_op[k] += rhs.n_op[k]; }
        all_prom = (all_prom && rhs.all_prom) ? 1 : 0;
        return *this;
    }
};

struct WsFinalPromReduce {
    long long n_prom;
    int       all_prom;
    int       first_prom;
    int       first_top_prom;
    KOKKOS_INLINE_FUNCTION WsFinalPromReduce()
        : n_prom(0), all_prom(1), first_prom(2147483647), first_top_prom(2147483647) {}
    KOKKOS_INLINE_FUNCTION WsFinalPromReduce &operator+=(const WsFinalPromReduce &rhs) {
        n_prom += rhs.n_prom;
        all_prom = (all_prom && rhs.all_prom) ? 1 : 0;
        if(rhs.first_prom < first_prom)         { first_prom     = rhs.first_prom; }
        if(rhs.first_top_prom < first_top_prom) { first_top_prom = rhs.first_top_prom; }
        return *this;
    }
};

struct WsItem1Reduce {
    int       loop_ok;
    int       outgrown;
    long long ext_comp;
    KOKKOS_INLINE_FUNCTION WsItem1Reduce() : loop_ok(1), outgrown(0), ext_comp(0) {}
    KOKKOS_INLINE_FUNCTION WsItem1Reduce &operator+=(const WsItem1Reduce &rhs) {
        loop_ok  = (loop_ok && rhs.loop_ok) ? 1 : 0;
        outgrown = (outgrown || rhs.outgrown) ? 1 : 0;
        ext_comp += rhs.ext_comp;
        return *this;
    }
};

struct WsKinScales {
    double v_com[3];
    double v_rms_type[6];
    double h_med_type[6];
    double kin_atime;
    double rho_geom_gas;
    double u_geom_gas;
};

GIZMO_GPU_FUNCTION static inline double ws_asinh_encode(double y_phys)
{
    return asinh(y_phys / WS_ASINH_S);
}

GIZMO_GPU_FUNCTION static inline double ws_asinh_decode(double z)
{
    const double zc = (z > 8.0) ? 8.0 : ((z < -8.0) ? -8.0 : z);
    return WS_ASINH_S * sinh(zc);
}

/* 40-byte wire key carrying identity + routing metadata; global uniqueness compares
 * strictly on the 4 identity fields (id, child, gen, type) ONLY. */
struct WsCaptureKey {
    uint64_t id;
    uint64_t child;
    uint64_t gen;
    int32_t  type;
    int32_t  origin_rank;
    int32_t  origin_slot;
    int32_t  pad;
};
static_assert(sizeof(WsCaptureKey) == 40, "WsCaptureKey wire size must be 40 bytes");

struct WsIdentKey {
    uint64_t id;
    uint64_t child;
    uint64_t gen;
    int32_t  type;
    int32_t  pad;
};

GIZMO_GPU_FUNCTION static inline bool ws_ident_less(const WsIdentKey &a, const WsIdentKey &b)
{
    if(a.id != b.id)       {return a.id < b.id;}
    if(a.child != b.child) {return a.child < b.child;}
    if(a.gen != b.gen)     {return a.gen < b.gen;}
    return a.type < b.type;
}

GIZMO_GPU_FUNCTION static inline bool ws_ident_eq(const WsIdentKey &a, const WsIdentKey &b)
{
    return a.id == b.id && a.child == b.child && a.gen == b.gen && a.type == b.type;
}

/* 32 KB L1-cache-resident 2-bit-hash Bloom prefilter (zero false negatives; eliminates >98% of
 * binary-search RAM hops when matching <=16k capture identities against O(10^7) particles). */
struct WsIdentBloom {
    static constexpr size_t   kWords = 4096;
    static constexpr uint64_t kMask  = (uint64_t)(kWords * 64 - 1);
    uint64_t bits[kWords]{};

    GIZMO_GPU_FUNCTION static inline uint64_t hash64(const WsIdentKey &k)
    {
        uint64_t h = k.id ^ (k.child * 0x9e3779b97f4a7c15ULL) ^
                     (k.gen * 0xbf58476d1ce4e5b9ULL) ^
                     ((uint64_t)(uint32_t)k.type * 0x94d049bb133111ebULL);
        h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27; h *= 0x94d049bb133111ebULL;
        return h ^ (h >> 31);
    }
    inline void insert(const WsIdentKey &k)
    {
        const uint64_t h  = hash64(k);
        const uint64_t b1 = h & kMask;
        const uint64_t b2 = (h >> 22) & kMask;
        bits[b1 >> 6] |= (1ULL << (b1 & 63ULL));
        bits[b2 >> 6] |= (1ULL << (b2 & 63ULL));
    }
    GIZMO_GPU_FUNCTION inline bool maybe_contains(const WsIdentKey &k) const
    {
        const uint64_t h  = hash64(k);
        const uint64_t b1 = h & kMask;
        const uint64_t b2 = (h >> 22) & kMask;
        return (((bits[b1 >> 6] >> (b1 & 63ULL)) & 1ULL) != 0ULL) &&
               (((bits[b2 >> 6] >> (b2 & 63ULL)) & 1ULL) != 0ULL);
    }
};

struct WsBasis {
    double h_i;
    double v_sig;
    double u_scale;
    double b_scale;
    double w[WS_NVEC][3];
};

/* Reconciled pre-closing-kick endpoint state: exact ws_eval_macro_base(t_0) + decoded neural residual.
 * Computing base + residual at t_0 guarantees capture and deployment share the exact same PM base
 * even while Mode 2 preserves live native PM cadence for intermediate sub-steps. */
struct WsResidual {
    double x_tgt[3];
    double v_tgt[3];
    double u_tgt;
    double x_und[3];
    double x_abs[3];
    double v_exp[3];
    double v_pm_abs[3];
    double u_exp;
#ifdef MAGNETIC
    double B_tgt[3];
    double B_exp[3];
#endif
};

struct WsEndpointRow {
    int32_t       origin_slot;
    int32_t       has_cell;
    particle_data p_end;
    gas_cell_data c_end;
};

/* Pre-computed macro opening-kick + drift base evaluated strictly at t_0 (All.cf_atime == a(t_0)). */
struct WsCapturedT0 {
    WsCaptureKey  key;
    int32_t       stratum;
    int32_t       has_cell;
    double        x_in[WS_IN_DIM];
    WsBasis       basis;
    double        x_base[3];
    double        v_base[3];
    double        u_base;
#ifdef MAGNETIC
    double        B_base[3];
#endif
    double        a_roll[3]  = {0.0, 0.0, 0.0};
    double        dtk_excess = 0.0;
    integertime   dti_sub    = 0;
};

struct WsWindowSlot {
    bool        active = false;
    int         k_idx  = 0;
    int         K      = 1;
    integertime t0     = -1;
    integertime t1     = -1;
    integertime dti_top = 0;
    integertime ti_pm_nat = 0;
    integertime pm_step_t0 = 0;
    uint64_t    req_strata_t0 = 0ULL;
    int         top_bin = 0;
    int         pm_expected_at_t1 = 0;
    long long   tot_numpart_t0 = 0;
    long long   tot_ngas_t0    = 0;
    uint64_t    open_deploy_epoch = 0ULL;
    int         l1_regime = 0;          /* 0=fallback, 2=neural-potential */
    uint64_t    l1_pot_gen = 0ULL;
    std::vector<WsCapturedT0> rows;
    std::vector<WsCaptureKey> global_keys;
};

struct WsL1Participant {
    int32_t  cls     = 0; /* 0=cl, 1=gas */
    int32_t  s_idx   = 0; /* 0..WS_NL1-1 */
    uint64_t pub_gen = 0ULL;
    int32_t  regime  = 0; /* 0..WS_N_L1_REGIMES-1 */
    int32_t  pad     = 0;
};

struct WsL1ProvGroup {
    int32_t  cls     = 0;
    int32_t  s_idx   = 0;
    int32_t  stratum = 0; /* 0..WS_N_STRATA_L1-1 */
    uint64_t pub_gen = 0ULL;
    std::vector<WsIdentKey> keys; /* deduplicated local reservoir, <= WS_L1_PROV_PER_GROUP */
};

struct WsSympKey {
    WsIdentKey ident{};
    uint64_t   vbits[3] = {0ULL, 0ULL, 0ULL};
};

static inline WsSympKey ws_make_symp_key(const particle_data &p)
{
    WsSympKey k{};
    k.ident = {(uint64_t)p.ID, (uint64_t)p.ID_child_number,
               (uint64_t)p.ID_generation, (int32_t)p.Type, 0};
    for(int d = 0; d < 3; ++d) {
        const double raw_v = (double)p.Vel[d];
        const double vd    = (raw_v == 0.0) ? 0.0 : raw_v;
        uint64_t vb = 0ULL;
        std::memcpy(&vb, &vd, sizeof(uint64_t));
        k.vbits[d] = vb;
    }
#ifdef BOX_SHEARING
    /* Omit shearing-phi velocity component from phase-space tie-breaker so periodic x-wraps
     * applying Shearing_Box_Vel_Offset during domain decomposition never perturb the key. */
    k.vbits[BOX_SHEARING_PHI_COORDINATE] = 0ULL;
#endif
#if defined(CBE_INTEGRATOR_OWN_MESH)
    /* Omit velocity bits for own-mesh massive CBE types because cbe_drift_kick_evaluate_gpu()
     * runs before the pre-gravity closing-kick hook inside do_second_halfstep_kick(). */
    if(CBE_INTEGRATOR_MASSIVE_DOES_TYPE(p.Type)) {
        k.vbits[0] = k.vbits[1] = k.vbits[2] = 0ULL;
    }
#endif
#if defined(DM_SIDM)
    /* Omit velocity bits for SIDM types that may scatter in AGSForce_calc() before closing kick. */
    if(((1 << p.Type) & (DM_SIDM)) != 0) {
        k.vbits[0] = k.vbits[1] = k.vbits[2] = 0ULL;
    }
#endif
#if defined(DO_FLUID_ALTSPECIES_DRAG_CALCULATION) && defined(GRAIN_PTYPES)
    /* Omit velocity bits for drag-coupled grain types modified in apply_grain_dragforce(). */
    if(((1 << p.Type) & (GRAIN_PTYPES)) != 0) {
        k.vbits[0] = k.vbits[1] = k.vbits[2] = 0ULL;
    }
#endif
    return k;
}

static inline bool ws_symp_key_less(const WsSympKey &a, const WsSympKey &b)
{
    if(ws_ident_less(a.ident, b.ident)) {return true;}
    if(ws_ident_less(b.ident, a.ident)) {return false;}
    for(int d = 0; d < 3; ++d) {
        if(a.vbits[d] != b.vbits[d]) {return a.vbits[d] < b.vbits[d];}
    }
    return false;
}

static inline bool ws_symp_key_eq(const WsSympKey &a, const WsSympKey &b)
{
    return ws_ident_eq(a.ident, b.ident) &&
           a.vbits[0] == b.vbits[0] && a.vbits[1] == b.vbits[1] &&
           a.vbits[2] == b.vbits[2];
}

/* Live audit comparison state: compares rolled-back ML endpoint against exact pure-native replay at t_1,
 * checking both global invariants (energy, canonical momentum) and a local matched-ID particle sample. */
struct WsAuditSample {
    WsIdentKey key{};
    int32_t    has_cell = 0;
    double     mass = 0.0;
    double     pos[3] = {0.0, 0.0, 0.0};
    double     vel[3] = {0.0, 0.0, 0.0};
    double     u_int  = 0.0;
    double     B_vec[3] = {0.0, 0.0, 0.0};
    double     h_scale = 1.0;
    double     v_scale = 1.0;
    double     a_roll[3]  = {0.0, 0.0, 0.0};
    double     dtk_excess = 0.0;
    integertime dti_sub   = 0;
};

struct WsL1AuditGroupSnap {
    int32_t  cls     = 0;
    int32_t  s_idx   = 0;
    int32_t  stratum = 0;
    int32_t  orig_reservoir_n = 0; /* exact globally deduplicated provenance reservoir size BEFORE snapshot */
    uint64_t pub_gen = 0ULL;
    std::vector<WsAuditSample> samples; /* ML endpoint states for keys in this group */
};

struct WsL1NestedProv {
    std::vector<WsL1ProvGroup>   groups;   /* <= WS_L1_MAX_PROV_GROUPS */
    std::vector<WsL1Participant> participants;
    std::vector<WsL1Participant> overflow_participants;
    void clear(void)
    {
        groups.clear();
        participants.clear();
        overflow_participants.clear();
    }
};

/* Cached registry offsets for SSOT conserved -> predicted_partner updates in Item 1. */
struct WsPartnerLayout {
    bool   ready = false;
    size_t off_vel = 0, off_vel_pred = 0;
    bool   has_vel_pred = false;
    size_t off_u = 0, off_u_pred = 0;
    bool   has_u_pred = false;
    size_t off_B = 0, off_B_pred = 0;
    bool   has_B_pred = false;
    size_t off_phi = 0, off_phi_pred = 0;
    bool   has_phi_pred = false;
};

struct WsPendingAudit {
    bool        active   = false;
    bool        is_l1_standalone = false;
    int         k_idx    = -1;
    uint64_t    audited_gen[WS_N_OPS_L0]{};
    integertime t1       = -1;
    double      e_tot_ml = 0.0;
    double      e_abs_ml = 0.0;
    double      p_can_ml[3] = {0.0, 0.0, 0.0};
    double      p_abs_ml    = 0.0;
    std::vector<WsAuditSample>     samples;
    std::vector<WsL1AuditGroupSnap> l1_groups;
    std::vector<WsL1Participant>   l1_participants;
    std::vector<WsL1Participant>   l1_overflow;
};

struct WsRollbackCkpt {
    bool     valid = false;
    uint64_t save_serial = 0ULL;
    int      saved_numpart = 0;
    int  saved_ngas    = 0;
    struct global_data_all_processes saved_all{};
    int  saved_flag_fullstep = 0;
    int  saved_numforceupdate = 0;
    int  saved_numforceupdate_sync = 0;
    long long saved_glob_numforceupdate = 0;
    int  saved_lowest_occ_glob = 0;
    int  saved_timebin_active[TIMEBINS]{};
    int  saved_timebin_count[TIMEBINS]{};
    int  saved_timebin_count_gas[TIMEBINS]{};
    int  saved_domain_reconstruct = 0;
    int  saved_tree_reconstruct = 0;
    int  saved_tree_moments_stale = 0;
    int  saved_domain_outgrown = 0;
    long long saved_runtime_min_let = 0;
    int  saved_stars_converted = 0;
    int  saved_gas_split = 0;
    int  saved_grains_promoted = 0;
    int  saved_sel_rnd = 0;
    long saved_fd_pos[11] = {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};
    WsBuf<particle_data> P_buf;
    WsBuf<gas_cell_data> CellP_buf;
#ifdef CHIMES
    int  chimes_nsp = 0;
    int  chimes_nspec = 0;
    std::vector<struct gasVariables> chimes_gas_buf;
    std::vector<ChimesFloat> chimes_abund_buf;
    std::vector<ChimesFloat> chimes_iso_buf;
    std::vector<ChimesFloat> chimes_g0_buf;
    std::vector<ChimesFloat> chimes_h2_buf;
#endif
};

struct WsModeBStage {
    bool        staged           = false;
    bool        eval_deferred_for_hermite   = false;
    bool        shadow_deferred_for_hermite = false;
    int         s_idx            = -1;
    int         S                = 0;
    int         regime           = 0;
    int         l1_bin           = 0;
    int         dom_bin          = 0;
    integertime t0               = -1;
    integertime t1               = -1;
    integertime dti_l1           = 0;
    integertime dti_dom          = 0;
    bool        pm_synced_at_t0  = false;
    bool        pm_expected_at_t1 = false;
    integertime ti_pm_nat_at_t0  = 0;
    uint64_t    cert_mask[WS_N_CLASSES]{};
    uint64_t    active_gen[WS_N_CLASSES]{};
    bool        reserved_audit   = false;
    std::vector<particle_data> cohort_t0_P;
    std::vector<gas_cell_data> cohort_t0_C;
    std::vector<double>        cohort_soft_t0;
    std::vector<double>        cohort_dt_prev_phys;
    std::vector<int>           cohort_ro_bins;
    std::vector<integertime>   cohort_dti;
    std::vector<uint8_t>       cohort_has_gas;
    std::vector<uint8_t>       cohort_hermite_elig;
    std::vector<gas_cell_data> staged_gas_end; /* exact :549 drifted & validated CellP predicted state */
    std::vector<int>           item1_dirty_buf;

    void clear(void)
    {
        staged = false;
        eval_deferred_for_hermite = false;
        shadow_deferred_for_hermite = false;
        s_idx = -1; S = 0; regime = 0; l1_bin = 0; dom_bin = 0;
        t0 = -1; t1 = -1; dti_l1 = 0; dti_dom = 0;
        pm_synced_at_t0 = false; pm_expected_at_t1 = false; ti_pm_nat_at_t0 = 0;
        cert_mask[0] = cert_mask[1] = 0ULL;
        active_gen[0] = active_gen[1] = 0ULL;
        reserved_audit = false;
        cohort_t0_P.clear();
        cohort_t0_C.clear();
        cohort_soft_t0.clear();
        cohort_dt_prev_phys.clear();
        cohort_ro_bins.clear();
        cohort_dti.clear();
        cohort_has_gas.clear();
        cohort_hermite_elig.clear();
        staged_gas_end.clear();
        item1_dirty_buf.clear();
    }
};

struct WsL1CapT0Snap {
    bool        valid = false;
    integertime t0    = -1;
    bool        pm_synced = false;
    integertime ti_pm_nat = 0;
    std::vector<int>           idx;
    std::vector<int>           bins;
    std::vector<particle_data> P_t0;
    std::vector<gas_cell_data> C_t0;
    std::vector<uint8_t>       has_gas;
    std::vector<uint8_t>       hermite_elig;
    std::vector<double>        soft_t0;
    std::vector<double>        dt_prev_phys;
    void clear() {
        valid = false;
        t0 = -1;
        pm_synced = false;
        ti_pm_nat = 0;
        idx.clear();
        bins.clear();
        P_t0.clear();
        C_t0.clear();
        has_gas.clear();
        hermite_elig.clear();
        soft_t0.clear();
        dt_prev_phys.clear();
    }
};

struct WsStepState {
    bool registered = false;
    bool finalized  = false;
    int  op_id[WS_N_OPS] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    MPI_Comm node_comm = MPI_COMM_NULL;
    int  node_rank = 0;
    int  node_size = 1;

    WsPartnerLayout partners;
    uint64_t discrete_event_epoch  = 0;
    uint64_t deploy_audit_epoch    = 0; /* monotonic counter bumped on every L0/L1 deploy or audit open */
    uint64_t next_hermite_epoch    = 1ULL;
    uint64_t next_ckpt_save_serial = 1ULL;
    uint64_t l0_ckpt_serial        = 0ULL;
    uint64_t l1_ckpt_serial        = 0ULL;
    WsModeBStage   modeb;
    WsL1CapT0Snap  l1_cap_t0_snap;
    int            l1_active_regime = 0;
    bool           l1_grav_used     = false;
    std::vector<Vec3<double>> l1_grav_a_roll;
    std::vector<double>       l1_grav_dtk_excess;
    std::vector<integertime>  l1_grav_dti_sub;
    std::vector<Vec3<double>> l1_grav_jerk_roll;
    std::vector<Vec3<double>> l1_grav_com_roll;
    std::vector<Vec3<double>> l1_grav_comp_dx_roll;
    std::vector<Vec3<double>> l1_grav_comp_dv_roll;
#ifdef BOX_SHEARING
    integertime pre_coriolis_ti = -1;
    std::vector<std::pair<WsIdentKey, Vec3<double>>> pre_coriolis_grav;
#endif
    /* Step B zero-rollback shadow audit state for standalone Mode B */
    bool        l1_shadow_active          = false;
    int         l1_shadow_s_idx           = -1;
    int         l1_shadow_regime          = 0;
    integertime l1_shadow_t0              = -1;
    integertime l1_shadow_t1              = -1;
    integertime l1_shadow_ti_pm_close     = 0;
    double      l1_shadow_coh_ledger_rel  = 0.0;
    long long   l1_shadow_tot_cohort      = 0;
    uint64_t    l1_shadow_gen[WS_N_CLASSES]{};
    std::vector<WsAuditSample> l1_shadow_samples;
    /* Step E post-force drift monitor for committed standalone Mode B endpoints */
    bool        l1_committed_monitor_pending = false;
    bool        l1_force_shadow_audit_next   = false;
    int         l1_monitor_s_idx             = -1;
    int         l1_monitor_regime            = 0;
    uint64_t    l1_monitor_gen[WS_N_CLASSES]{};
    std::vector<WsIdentKey>   l1_monitor_keys;
    std::vector<Vec3<double>> l1_monitor_a_roll;
    /* Exact fine-substep symplectic closing-kick correction staged when a standalone L1 window
     * commits its endpoint state after the drift, and applied inside do_second_halfstep_kick()
     * after any CBE block and before gravity kicks / boundary handling. */
    bool                      l1_symp_close_pending   = false;
    long long                 l1_symp_ident_epoch     = 0;
    long long                 l1_symp_gas_elig_epoch  = 0;
    integertime               l1_symp_t0              = 0;
    integertime               l1_symp_t1              = 0;
    std::vector<int>          l1_symp_idx;
    std::vector<WsSympKey>    l1_symp_keys;
    std::vector<Vec3<double>> l1_symp_a_roll;
    std::vector<double>       l1_symp_dtk_ex;
    std::vector<integertime>  l1_symp_dti_sub;
    uint64_t l0_hermite_epoch     = 0ULL;
    uint64_t l1_hermite_epoch     = 0ULL;
    bool     macro_abort_pending   = false; /* strictly rank-uniform (only set after MPI_Allreduce) */
    bool     l1_abort_pending      = false; /* strictly rank-uniform (only set after MPI_Allreduce) */
    bool     macro_local_mut_abort = false; /* rank-local mutation flag; collectively OR'd at step boundaries */
    bool     l1_local_mut_abort    = false; /* rank-local mutation flag; collectively OR'd at step boundaries */
    bool     l0_audit_forced_this_window   = false;
    bool     l1_reserved_audit_this_window = false;

    /* Persistent GPU read-only native bin, table mirror, identity-count, & inference tile buffers */
    int         *d_ro_bins       = nullptr;
    integertime *d_ro_ti         = nullptr;
    size_t       d_ro_cap        = 0;
    bool         d_ro_ti_valid   = false;
    double      *d_dk_tables     = nullptr;
    double      *d_eval_x        = nullptr;
    double      *d_eval_y        = nullptr;
    uint8_t     *d_eval_ood      = nullptr;
    WsBasis     *d_eval_basis    = nullptr;
    uint8_t     *d_eval_feat_ok  = nullptr;
    int         *d_eval_all_act  = nullptr;
    WsBuf<int>   d_eval_op_idx[WS_N_OPS_L0];
    WsIdentKey  *d_ident_ids     = nullptr;
    int         *d_ident_counts  = nullptr;
    size_t       d_ident_cap     = 0;
    WsIdentBloom *d_ident_bloom  = nullptr;
    std::vector<int>         h_ro_bins;
    std::vector<integertime> h_ro_ti;
    bool         ro_valid_this_step    = false;
    bool         ro_deferred_to_native = false;
    int          ro_top_bin            = 0;
    integertime  ro_dti_top         = 0;
    bool         pm_synced_at_t0    = true;
    integertime  ti_pm_nat_at_t0    = 0;
#ifdef SUPER_TIMESTEP_DIFFUSION
    bool         sts_boundary_at_t0 = true;
    integertime  sts_min_gas_ro_ti_at_t0 = TIMEBASE;
    long long    sts_skip_cnt       = 0;
#endif
    long long    parity_checked_steps = 0;
    long long    parity_mismatch_tot  = 0;
    bool         parity_failed        = false;
    long long    n_full_steps_seen    = 0;

    /* Global box kinematics refreshed once per full step (strictly O(N_active) on full steps) */
    bool      kin_valid_this_step = false;
    long long kin_last_full_step  = -1000;
    double v_com[3] = {0.0, 0.0, 0.0};
    double v_rms_type[6] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    double h_med_type[6] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    double kin_atime     = 1.0;
    double rho_geom_gas  = 1.0;
    double u_geom_gas    = 1.0;

    /* Active macro-step state */
    bool        macro_active         = false;
    bool        macro_all_promoted   = false;
    int         macro_k_idx          = -1;
    int         macro_K              = 1;
    int         macro_bin            = 0;
    integertime macro_dt_step        = 0;
    integertime macro_t0             = -1;
    integertime macro_t1             = -1;
    bool        macro_override_pm    = false;
    bool        macro_pm_expected_at_t1 = false;
    bool        exp_state_ready      = false;
    uint64_t    macro_cert_mask[WS_N_CLASSES]{};
    long long   topo_decomps_t0      = 0;
    long long   topo_rearranges_t0   = 0;
    long long   macro_tot_numpart_t0 = 0;
    long long   macro_tot_ngas_t0    = 0;
    integertime blocked_t0           = -1;
    double      e_tot_t0             = 0.0;
    double      e_abs_t0             = 0.0;
    double      m_tot_t0             = 0.0;
    double      p_can_t0[3]          = {0.0, 0.0, 0.0}; /* conserved canonical sum m_i * P[i].Vel */
    double      p_abs_t0             = 0.0;
    WsBuf<uint8_t>          promoted_mask;
    WsBuf<WsResidual>       y_res_host;
    int                     y_res_valid_n = 0;
    /* O(n_moved) rearrange_particle_sequence & split/merge tracking */
    bool                    in_rearrange              = false;
    bool                    rearrange_has_conversions = false;
    bool                    rearrange_touched_l0      = false;
    bool                    rearrange_touched_l1      = false;
    long long               rearrange_clean_survivals = 0;
    std::vector<int>        l1_pos_of_slot;
    std::vector<uint32_t>   l1_pos_mark;
    uint32_t                l1_pos_stamp = 0u;
#ifdef HERMITE_INTEGRATION
    std::vector<WsIdentKey> k1_hermite_ids;
    WsIdentBloom            k1_hermite_bloom{};
#endif
    WsRollbackCkpt          ckpt;
    WsPendingAudit          pending_audit;

    /* Aligned capture slots (1 per K in {1, 2, 4, 8, 16}), split across 2 physics classes (cl/gas) */
    WsWindowSlot cap_slots[WS_NK_ALL];
    uint64_t     obs_seq = 1ULL;
    double       t_register_wtime = 0.0;
    double       cpu_snap_at_register = 0.0;
    long long    n_cap_harvests_done = 0;
    long long    preimage_ok_stratum[WS_NK_ALL][WS_N_STRATA]{};
    long long    preimage_discard_stratum[WS_NK_ALL][WS_N_STRATA]{};
    long long    captured_windows[WS_NK_ALL]{};
    long long    cap_open_attempts[WS_NK_ALL]{};
    long long    last_hi_yield_prev_c[WS_NK_ALL]{};
    long long    hi_yield_cnt[WS_NK_ALL]{};
    long long    captured_rows_submitted[WS_N_OPS_L0][WS_NK_ALL]{};
    long long    last_freeze_rows[WS_N_OPS_L0][WS_NK_ALL]{};
    uint64_t     last_pub_gen[WS_N_OPS_L0][WS_NK_ALL]{};
    uint64_t     last_cert_mask[WS_N_OPS_L0][WS_NK_ALL]{};
    uint64_t     cap_retire_retry_gen[WS_N_OPS_L0][WS_NK_ALL]{};
    uint64_t     last_req_strata = 0ULL;
    double       last_sub_work[WS_N_STRATA]{};
    bool         req_strata_valid_this_step = false;
    long long    next_audit_commit[WS_NK_ALL] = {4, 4, 4, 4, 4};
    uint64_t     audit_retired_gen[WS_N_OPS_L0][WS_NK_ALL]{}; /* rank-uniform: retired while pub_gen <= audit_retired_gen */
    long long    audit_pass_cnt[WS_NK_ALL]{};
    long long    audit_fail_cnt[WS_NK_ALL]{};
    long long    audit_drop_cnt[WS_NK_ALL]{};
    int          cap_backoff_gap[WS_NK_ALL]{};
    long long    next_cap_full_step[WS_NK_ALL]{};
    bool         tgt_diag_printed[WS_NK_ALL]{};

    /* Level-1 (Sub-Hierarchy) Macro-Window State (S in {2, 4, 8}) */
    bool        l1_active             = false;
    bool        l1_is_standalone      = false; /* true = Mode B (per-rank >= 25%), false = Mode A (nested in L0) */
    bool        l1_all_promoted       = false;
    int         l1_s_idx              = -1;
    int         l1_S                  = 1;
    int         l1_bin                = 0;
    int         l1_dom_bin            = 0;
    integertime l1_dt_step            = 0;
    integertime l1_dti_dom            = 0;
    integertime l1_t0                 = -1;
    integertime l1_t1                 = -1;
    integertime l1_blocked_t0         = -1;
    bool        l1_pm_synced_at_t0    = false;
    integertime l1_ti_pm_nat_at_t0    = 0;
    bool        l1_pm_expected_at_t1  = false;
    bool        l1_exp_state_ready    = false;
    uint64_t    l1_cert_mask[WS_N_CLASSES]{};
    uint64_t    l1_active_gen[WS_N_CLASSES]{};
    long long   l1_topo_decomps_t0    = 0;
    long long   l1_topo_rearranges_t0 = 0;
    double      l1_m_tot_t0           = 0.0;
    double      l1_p_can_t0[3]        = {0.0, 0.0, 0.0};
    double      l1_p_abs_t0           = 0.0;
    double      l1_e_tot_t0           = 0.0;
    double      l1_e_abs_t0           = 0.0;
    /* Compact O(N_sub) buffers for L1 read-only bins, ownership, and residuals */
    std::vector<int>         l1_ro_idx;
    std::vector<int>         l1_ro_bins;
    std::vector<integertime> l1_ro_ti;
    bool                     l1_ro_valid_this_step = false;
    bool                     l1_ro_deferred_to_native = false;
    int                      l1_ro_dom_bin = 0;
    integertime              l1_ro_dti_dom = 0;
    integertime              l1_ro_ti_next_coarse = TIMEBASE;
    std::vector<int>         l1_active_idx;       /* sorted/direct particle indices promoted or active in L1 */
    std::vector<uint8_t>     l1_own_state;        /* WS_OWN_NONE / WS_OWN_ACTIVE / WS_OWN_RETIRED aligned to l1_active_idx */
    std::vector<int8_t>      l1_stratum_of;       /* local stratum 0..WS_N_STRATA_L1-1 aligned to l1_active_idx */
    std::vector<WsResidual>  l1_y_res;            /* aligned to l1_active_idx */
    /* Fast O(1) lookup table for particle_is_promoted(i) during L1 t_0 assignment (stamped by l1_assign_stamp) */
    std::vector<uint32_t>    l1_assign_mark;
    uint32_t                 l1_assign_stamp = 0u;
    /* Persistent bounded provenance across enclosing L0 window + pre-migration L1 endpoint staging */
    WsL1NestedProv           l0_nested_prov;
    WsL1NestedProv           l1_endpoint_prov;
    WsPendingAudit           l1_pending_audit;
    /* L1 capture slots (1 per S in {2, 4, 8, 16, 32}) */
    WsWindowSlot l1_cap_slots[WS_NL1];
    long long    l1_substeps_seen = 0;
    long long    l1_parity_checked = 0;
    long long    l1_captured_windows[WS_NL1]{};
    long long    l1_cap_open_attempts[WS_NL1]{};
    long long    l1_captured_rows_submitted[WS_N_OPS_L1][WS_NL1]{};
    long long    l1_last_freeze_rows[WS_N_OPS_L1][WS_NL1]{};
    long long    l1_preimage_ok[WS_NL1][WS_N_CLASSES * WS_N_STRATA_L1]{};
    long long    l1_preimage_dis[WS_NL1][WS_N_CLASSES * WS_N_STRATA_L1]{};
    uint64_t     l1_last_pub_gen[WS_N_OPS_L1][WS_NL1]{};
    uint64_t     l1_last_cert_mask[WS_N_OPS_L1][WS_NL1]{};
    uint64_t     l1_audit_retired_gen[WS_N_OPS_L1][WS_NL1]{};
    uint64_t     l1_cap_retire_retry_gen[WS_N_OPS_L1][WS_NL1]{};
    /* Generation-bound 16/32 audit counters & 3-miss retirement */
    uint64_t     l1_audit_gen[WS_N_OPS_L1][WS_NL1]{};
    long long    l1_commits_since_audit[WS_N_OPS_L1][WS_NL1]{};
    int          l1_missed_audit_cnt[WS_N_OPS_L1][WS_NL1]{};
    bool         l1_audit_due[WS_N_OPS_L1][WS_NL1]{};
    bool         l1_audit_suspended[WS_N_OPS_L1][WS_NL1]{};
    /* Pure on-the-fly ML Neural Potential (Head::Potential) frame & diagnostics */
    bool         l1_pot_binding_set[WS_NL1]{};
    uint64_t     l1_pot_gen_bound[WS_NL1]{};
    uint64_t     l1_pot_ctx_epoch       = 1ULL;
    long long    l1_pot_rows_submitted  = 0;
    long long    l1_pot_last_freeze_rows = 0;
    long long    l1_pot_accum_rows      = 0;
    integertime  l1_pot_accum_ti0       = -1;
    long long    l1_pot_retrain_min_n   = 0;
    int          l1_pot_retrain_wait_skips = 0;
    uint64_t     l1_pot_last_pub_gen    = 0ULL;
    bool         l1_pot_retrain_needed  = false;
    uint64_t     l1_pot_frame_pending_tok = 0ULL;
    bool         l1_pot_frame_pending_is_full = false;
    bool         l1_pot_frame_active_is_full  = false;
    integertime  l1_pot_pending_full_dti_ceil = 0;
    int          l1_pot_pending_full_top_bin  = 0;
    integertime  l1_pot_full_dti_ceil         = 0;
    int          l1_pot_full_top_bin          = 0;
    bool         l1_cap_suppressed_backoff[WS_NL1]{};
    ml_neural_pot::NeuralPotFrame l1_pot_frame_pending{};
    ml_neural_pot::NeuralPotFrame l1_pot_frame_active{};
    uint64_t     l1_npot_ood_rejects    = 0ULL;
    uint64_t     l1_npot_nonfin_rejects = 0ULL;
    uint64_t     l1_npot_bdet_rejects   = 0ULL;
    uint64_t     l1_npot_budget_defers  = 0ULL;
    uint64_t     l1_npot_unrep_defers   = 0ULL;
    uint64_t     l1_npot_uncal_defers   = 0ULL;
    long long    l1_npot_wins           = 0;
    double       l1_npot_da_t0_last     = 0.0;
    long long    l1_audit_signed_n[WS_N_OPS_L1][WS_NL1]{};
    double       l1_audit_signed_sum[WS_N_OPS_L1][WS_NL1]{};
    double       l1_audit_signed_sum2[WS_N_OPS_L1][WS_NL1]{};
    double       l1_audit_cum_e_drift[WS_N_OPS_L1][WS_NL1]{};
    int          l1_cap_backoff_gap[WS_NL1]{};
    long long    l1_next_cap_substep[WS_NL1]{};
    int          l1_consec_rejects[WS_NL1]{};
    long long    l1_backoff_until_substep[WS_NL1]{};
    long long    l1_backoff_skips[WS_NL1]{};
    long long    l1_attempts[WS_NL1]{};
    long long    l1_commits_nested[WS_NL1]{};
    long long    l1_commits_standalone[WS_NL1]{};
    long long    l1_rej_pre[WS_NL1]{};
    long long    l1_rej_item1[WS_NL1]{};
    long long    l1_rej_post[WS_NL1]{};
    long long    l1_audits[WS_NL1]{};
    long long    l1_audit_pass[WS_NL1]{};
    long long    l1_audit_fail[WS_NL1]{};
    long long    l1_audit_drop[WS_NL1]{};
    bool         l1_tgt_diag_printed[WS_NL1]{};
    /* Mode B & Mode A full-cost profitability EMAs (all rank-uniform via MPI_MAX) */
    double       ema_ckpt_s = 0.25;
    double       ema_inv_s  = 0.05;
    double       ema_audit_amort_s  = 0.0;
    double       ema_reject_amort_s = 0.0;
    double       ema_substep_s_per_pstep = 0.0;
    double       ema_substep_s_by_logN[8]{};
    bool         have_substep_s_by_logN[8]{};
    double       ema_l1_rollout_s[WS_NL1]{};
    double       last_substep_wtime = 0.0;
    double       last_substep_dur_s = 0.0;
    double       last_substep_psteps = 0.0;
    long long    last_substep_n_act  = 0;
    bool         have_substep_rate = false;
    double       macro_t0_wtime = 0.0;
    double       l1_modea_reject_cost_ema[WS_NL1]{};
    double       l1_modeb_min_rank_frac_seen = 1.0;
    long long    l1_modeb_frac_vetos = 0;
    bool         last_item1_needs_tree_rebuild = true;

    /* Per-K exponential rejection back-off (prevents repeated full-step rollback thrashing) */
    int          consec_rejects[WS_NK_ALL]{};
    long long    backoff_until_full_step[WS_NK_ALL]{};
    long long    backoff_skips[WS_NK_ALL]{};
    long long    cap_defer_cnt[WS_NK_ALL]{};

    /* Raw-evidence counters & charged foreground timers */
    long long n_macro_attempts[WS_NK_ALL]{};
    long long n_macro_commits[WS_NK_ALL]{};
    long long n_macro_rej_pre[WS_NK_ALL]{};
    long long n_macro_rej_item1[WS_NK_ALL]{};
    long long n_macro_rej_post[WS_NK_ALL]{};
    long long n_macro_audits[WS_NK_ALL]{};
    long long n_ood_demoted_tot = 0;
    long long n_item1_ext_comp_tot = 0;
    double    wall_ro_bins_s  = 0.0;
    double    wall_prop_s     = 0.0;
    double    wall_prop_ext_s = 0.0;
    double    wall_prop_gpu_s = 0.0;
    double    wall_prop_base_s = 0.0;
    double    wall_pm_track_s = 0.0;
    double    wall_ckpt_s     = 0.0;
    double    wall_item1_s    = 0.0;
    double    wall_restore_s  = 0.0;
    double    wall_capture_s  = 0.0;
    double    wall_l1_capture_s = 0.0;
    double    wall_pot_seed_s = 0.0;
    double    wall_cap_boot_s = 0.0;
    bool      l0_boot_cap_recorded = false;
    bool      l0_boot_harvest_recorded = false;
    bool      pot_boot_cap_recorded = false;
    long long n_l1_cap_harvests_done = 0;
};

static WsStepState g_wss;

/* Single source of truth for the Law 2 capture budget: all steady-state capture (L0 + L1 +
 * potential seed) shares <= 0.30% of ex-IO, leaving headroom for the other ML rows under the
 * 0.5% floor; only the one-off first-occurrence open/harvest/seed cost, bounded at 1.5 s, is exempt. */
static constexpr double WS_CAP_COMBINED_FRAC = 0.0030;
static constexpr double WS_CAP_BOOT_MAX_S    = 0.40;

/* ---- Helpers ---- */

static inline int ws_l1_op_sub(int reg, int cls)
{
    const int r = (reg >= 0 && reg < WS_N_L1_REGIMES) ? reg : 0;
    const int c = (cls >= 0 && cls < WS_N_CLASSES) ? cls : 0;
    return r * WS_N_CLASSES + c;
}

static inline int ws_l1_expected_regime(long long n_act_glob)
{
    (void)n_act_glob;
#if ML_ANY_GRAVITY_ACTIVE
    return 2; /* Pure on-the-fly ML Neural Potential regime */
#else
    return 0;
#endif
}

static inline int ws_op_num_slots(int op)
{
    if(op < WS_N_CLASSES) {return WS_NK_TOP;}
    if(op < WS_N_OPS_L0)  {return WS_NK_SUB;}
    if(op == WS_OP_L1_POT) {return 1;}
    return WS_NL1;
}

static inline int ws_op_slot_for_k(int op, int k)
{
    if(op < WS_N_CLASSES) {return (k >= 1 && k < WS_NK_ALL) ? (k - 1) : -1;}
    if(op < WS_N_OPS_L0)  {return (k >= 0 && k < WS_NK_SUB) ? k : -1;}
    if(op == WS_OP_L1_POT) {return (k == 0) ? 0 : -1;}
    return (k >= 0 && k < WS_NL1) ? k : -1;
}

#ifdef HERMITE_INTEGRATION
static inline uint64_t ws_alloc_hermite_epoch(void)
{
    for(int tries = 0; tries < 8; ++tries) {
        uint64_t e = g_wss.next_hermite_epoch;
        g_wss.next_hermite_epoch = (e == std::numeric_limits<uint64_t>::max()) ? 1ULL : (e + 1ULL);
        if(e != 0ULL && e != g_wss.l0_hermite_epoch && e != g_wss.l1_hermite_epoch) {
            return e;
        }
    }
    return 1ULL;
}
#endif

static inline bool ws_l1_slot_is_retired_sub(int l1o, int s, uint64_t pgen)
{
    return (g_wss.l1_audit_retired_gen[l1o][s] != 0ULL && pgen <= g_wss.l1_audit_retired_gen[l1o][s]);
}

static inline void ws_l1_sync_gen_counters_sub(int l1o, int s, uint64_t pgen)
{
    if(pgen > 0ULL && pgen != g_wss.l1_audit_gen[l1o][s]) {
        g_wss.l1_audit_gen[l1o][s]           = pgen;
        g_wss.l1_commits_since_audit[l1o][s] = 0;
        g_wss.l1_missed_audit_cnt[l1o][s]    = 0;
        g_wss.l1_audit_due[l1o][s]           = false;
        g_wss.l1_audit_suspended[l1o][s]     = false;
        g_wss.l1_audit_signed_n[l1o][s]      = 0;
        g_wss.l1_audit_signed_sum[l1o][s]    = 0.0;
        g_wss.l1_audit_signed_sum2[l1o][s]   = 0.0;
        g_wss.l1_audit_cum_e_drift[l1o][s]   = 0.0;
    }
}

static inline bool ws_any_capture_or_audit_active(void)
{
    if(g_wss.pending_audit.active || g_wss.l1_pending_audit.active) {return true;}
    for(int k = 0; k < WS_NK_ALL; ++k) {if(g_wss.cap_slots[k].active) {return true;}}
    for(int s = 0; s < WS_NL1; ++s)    {if(g_wss.l1_cap_slots[s].active) {return true;}}
    return false;
}

static inline void ws_note_l1_slot_reject(int s)
{
    if(s < 0 || s >= WS_NL1) {return;}
    g_wss.l1_consec_rejects[s]++;
    const int sh = std::min(g_wss.l1_consec_rejects[s] - 1, 10);
    g_wss.l1_backoff_until_substep[s] = g_wss.l1_substeps_seen + (1LL << sh);
}

static inline void ws_invalidate_all_open_captures(void)
{
    for(int j = 0; j < WS_NK_ALL; ++j) {
        if(g_wss.cap_slots[j].active) {
            g_wss.cap_slots[j].active = false;
            g_wss.cap_slots[j].rows.clear();
            g_wss.cap_slots[j].global_keys.clear();
        }
    }
    for(int s = 0; s < WS_NL1; ++s) {
        if(g_wss.l1_cap_slots[s].active) {
            g_wss.l1_cap_slots[s].active = false;
            g_wss.l1_cap_slots[s].rows.clear();
            g_wss.l1_cap_slots[s].global_keys.clear();
        }
    }
}

static inline bool ws_any_l1_suspended_gen(void)
{
    for(int l1o = 0; l1o < WS_N_OPS_L1; ++l1o) {
        for(int s = 0; s < WS_NL1; ++s) {
            if(g_wss.l1_audit_suspended[l1o][s] &&
               g_wss.l1_audit_gen[l1o][s] > 0ULL &&
               !ws_l1_slot_is_retired_sub(l1o, s, g_wss.l1_audit_gen[l1o][s])) {
                return true;
            }
        }
    }
    return false;
}

/* Shared SSOT PM step convention for capture opening, preimage close, and deploy base/close:
 * unsynchronized K=1 windows (!pm_synced_t0 && PM_Ti_endstep > t1) apply 0 PM kicks everywhere. */
static inline integertime ws_window_pm_step(int K, bool pm_synced_t0, integertime ti_pm_nat, integertime dti_top)
{
    return (K >= 2 || (pm_synced_t0 && ti_pm_nat == dti_top)) ? ti_pm_nat : 0;
}

static inline void ws_clear_k1_hermite_ids(void)
{
#ifdef HERMITE_INTEGRATION
    g_wss.k1_hermite_ids.clear();
    g_wss.k1_hermite_bloom = WsIdentBloom{};
#endif
}

static inline int ws_op_for_stratum(int st)
{
    const int cls = (st >= WS_N_STRATA_CLASS) ? 1 : 0;
    const int jb  = st - cls * WS_N_STRATA_CLASS;
    return (jb == 0) ? cls : (WS_N_CLASSES + cls);
}

static inline int ws_local_stratum(int st)
{
    const int cls = (st >= WS_N_STRATA_CLASS) ? 1 : 0;
    const int jb  = st - cls * WS_N_STRATA_CLASS;
    return (jb == 0) ? 0 : (jb - 1);
}

static inline bool ws_slot_is_retired(int op, int k, uint64_t pgen)
{
    return (g_wss.audit_retired_gen[op][k] != 0ULL && pgen <= g_wss.audit_retired_gen[op][k]);
}

/* Synchronize authentic coexistence native-only overrides on PM & cooling predictors:
 * force 100% pure native PM and thermochemistry strictly while whole-state capture or
 * native audit replay is active, while permitting full PM/cooling acceleration during
 * deployed macro windows and normal steps (resolving Law 1 blanket-mode veto). */
static void ws_sync_coexistence_overrides(void)
{
    const bool need_native = ws_any_capture_or_audit_active();
    ml_op_cooling_set_native_only_override(need_native);
}

static inline uint64_t ws_class_req_mask(uint64_t req_strata_glob, int cls)
{
    return (cls == 0) ? (req_strata_glob & 0xFFULL) : ((req_strata_glob >> WS_N_STRATA_CLASS) & 0xFFULL);
}

static inline void ws_note_slot_reject(int k)
{
    if(k < 0 || k >= WS_NK_ALL) {return;}
    g_wss.consec_rejects[k]++;
    const int sh = std::min(g_wss.consec_rejects[k] - 1, 10);
    g_wss.backoff_until_full_step[k] = g_wss.n_full_steps_seen + (1LL << sh);
}

static void ws_init_partner_layout(void)
{
    if(g_wss.partners.ready) {return;}
    size_t nf = 0;
    const ml_state::Field *flds = ml_state::fields(nf);
    auto bind_pair = [&](const char *name, ml_state::Storage st, size_t expect_ncomp,
                         size_t &off_p, size_t &off_q, bool &has_q) {
        const ml_state::Field *fp = ml_state::find_field(name, st);
        if(!fp || !flds) {return;}
        const size_t idx = (size_t)(fp - flds);
        const int q = ml_state::predicted_partner(idx);
        if(q >= 0 && (size_t)q < nf) {
            const ml_state::Field &fq = flds[(size_t)q];
            if(fq.storage == ml_state::Storage::Cell &&
               fq.shape.scalar == ml_state::NativeScalar::Floating &&
               fq.shape.scalar_bytes == sizeof(MyFloat) &&
               fq.shape.components == expect_ncomp &&
               fq.elements == 1) {
                off_p = fp->offset;
                off_q = fq.offset;
                has_q = true;
            }
        }
    };
    bind_pair("Vel",            ml_state::Storage::Particle, 3, g_wss.partners.off_vel, g_wss.partners.off_vel_pred, g_wss.partners.has_vel_pred);
    bind_pair("InternalEnergy", ml_state::Storage::Cell,     1, g_wss.partners.off_u,   g_wss.partners.off_u_pred,   g_wss.partners.has_u_pred);
    bind_pair("B",              ml_state::Storage::Cell,     3, g_wss.partners.off_B,   g_wss.partners.off_B_pred,   g_wss.partners.has_B_pred);
    bind_pair("Phi",            ml_state::Storage::Cell,     1, g_wss.partners.off_phi, g_wss.partners.off_phi_pred, g_wss.partners.has_phi_pred);
    g_wss.partners.ready = true;
}

static double ws_read_mem_available_bytes(void)
{
    FILE *fp = std::fopen("/proc/meminfo", "r");
    if(!fp) {return 0.0;}
    char line[256];
    double kb = 0.0;
    while(std::fgets(line, (int)sizeof(line), fp) != nullptr) {
        unsigned long long val = 0;
        if(std::sscanf(line, "MemAvailable: %llu kB", &val) == 1) {
            kb = (double)val;
            break;
        }
    }
    std::fclose(fp);
    return kb * 1024.0;
}

static void ws_ensure_node_comm(void)
{
    if(g_wss.node_comm != MPI_COMM_NULL) {return;}
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, ThisTask, MPI_INFO_NULL, &g_wss.node_comm);
    if(g_wss.node_comm != MPI_COMM_NULL) {
        MPI_Comm_rank(g_wss.node_comm, &g_wss.node_rank);
        MPI_Comm_size(g_wss.node_comm, &g_wss.node_size);
    }
}

/* Node-local single-checkpoint RAM + GPU HBM gate (fail-closed if >0.70*MemAvail; zero compile-time refusals). */
static bool ws_check_ram_gate_nbuf1(void)
{
    ws_ensure_node_comm();
    if(g_wss.node_comm == MPI_COMM_NULL) {return false;}
    const double b_part = (double)All.MaxPart * (double)sizeof(particle_data);
    const double b_cell = (double)All.MaxPartGas * (double)sizeof(gas_cell_data);
    const double b_yres = (double)All.MaxPart * ((double)sizeof(WsResidual) + (double)sizeof(uint8_t));
    const double b_cap_t0 = (double)WS_NK_ALL * (double)WS_GLOB_CAP * (double)sizeof(WsCapturedT0)
                          / (double)std::max(1, NTask);
    const double b_keys = (double)WS_NK_ALL * (double)WS_GLOB_CAP * (double)sizeof(WsCaptureKey);
    /* Conservative harvest budget (skewed endpoint concentration also checked live before Alltoallv) */
    const double b_harv = 2.0 * (double)WS_GLOB_CAP * (double)sizeof(WsEndpointRow)
                        / (double)std::max(1, g_wss.node_size);
    double b_ext = (double)sizeof(SelRnd);
#ifdef CHIMES
    b_ext += (double)All.MaxPartGas * ((double)sizeof(struct gasVariables) +
             (double)(ChimesGlobalVars.totalNumberOfSpecies + 3 * ChimesGlobalVars.N_spectra) * (double)sizeof(ChimesFloat));
#endif
#if defined(MHD_MODIFIED_GRADIENT) && !defined(MHD_MODIFIED_GRADIENT_CG_ONLY)
    /* Conservative scratch margin for external HYPRE/PARDISO solver workspaces alongside live MemAvailable */
    b_ext += b_cell;
#endif
    const double b_mig  = 0.25 * (b_part + b_cell) + (double)All.MaxPart * (double)sizeof(peanokey);
    /* Subtract already-allocated retained checkpoint and residual buffers so we measure incremental RAM */
    const double b_retained = (double)g_wss.ckpt.P_buf.capacity() * (double)sizeof(particle_data)
                            + (double)g_wss.ckpt.CellP_buf.capacity() * (double)sizeof(gas_cell_data);
    const double b_yres_ret = (double)g_wss.y_res_host.capacity() * (double)sizeof(WsResidual);
    const double b_ckpt_inc = DMAX(0.0, (b_part + b_cell) - b_retained);
    const double b_yres_inc = DMAX(0.0, b_yres - b_yres_ret);
    const double b_rank = b_ckpt_inc + b_ext + b_yres_inc + b_cap_t0 + b_keys + b_harv + b_mig
                        + 80.0 * 1024.0 * 1024.0;

    double node_sum = 0.0;
    MPI_Allreduce(&b_rank, &node_sum, 1, MPI_DOUBLE, MPI_SUM, g_wss.node_comm);
    double mem_avail = 0.0;
    if(g_wss.node_rank == 0) {mem_avail = ws_read_mem_available_bytes();}
    MPI_Bcast(&mem_avail, 1, MPI_DOUBLE, 0, g_wss.node_comm);

    const size_t dev_need = (size_t)All.MaxPart * (sizeof(int) + sizeof(integertime))
                          + (size_t)WS_TILE_N * ((WS_IN_DIM + WS_OUT_DIM) * sizeof(double) + sizeof(uint8_t));
    const bool dev_ok = (g_wss.d_ro_cap >= (size_t)All.MaxPart && g_wss.d_eval_x != nullptr)
                      ? true : gizmo_device_has_room(dev_need, 0.5);

    int ok_loc = (mem_avail > 0.0 && node_sum <= 0.70 * mem_avail && dev_ok) ? 1 : 0;
    int ok_all = 0;
    MPI_Allreduce(&ok_loc, &ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    return (ok_all != 0);
}

static bool ws_mutually_exclusive_clear(void)
{
    int loc_ok = 1;
    if(ml_deploy_active_open_windows() > 0) {loc_ok = 0;}
#ifdef ML_SUPERSTEP
    if(ml_superstep_is_window_open()) {loc_ok = 0;}
#endif
#ifdef GRAVITY_DEEP_ORBIT
    if(ml_deep_orbit_is_window_open()) {loc_ok = 0;}
#endif
#ifdef GRAVITY_FEWBODY_MULTIPLES
    if(ml_fewbody_is_window_open()) {loc_ok = 0;}
#endif
    if(Gas_split != 0) {loc_ok = 0;}
#if defined(GRAIN_FLUID) && defined(GRAIN_FLUID_PROMOTION)
    if(Grains_promoted != 0) {loc_ok = 0;}
#endif
    int glob_ok = 0;
    MPI_Allreduce(&loc_ok, &glob_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    return (glob_ok != 0);
}

/* Regularized unit-free 3-vector normalization: w / sqrt(|w|^2 + eps_r^2). */
GIZMO_GPU_FUNCTION static inline void ws_reg_vec(const double in[3], double out[3], double &mag_out)
{
    const double n2 = in[0]*in[0] + in[1]*in[1] + in[2]*in[2];
    mag_out = sqrt(n2);
    const double inv = 1.0 / sqrt(n2 + WS_EPS_R * WS_EPS_R);
    out[0] = in[0] * inv;
    out[1] = in[1] * inv;
    out[2] = in[2] * inv;
}

/* Exact per-event-family discrete-event admission predicate:
 * keep Ketju-regularized bodies, active star-forming gas cells (CellP.Sfr > 0), and
 * sink particles (Type==5 under SINK_PARTICLES) strictly native so discrete-event timing
 * granularity is preserved identically to native GIZMO. */
GIZMO_GPU_FUNCTION static inline bool ws_particle_excluded_native_only(int i, int ngas,
                                                                       const particle_data *pp,
                                                                       const gas_cell_data *cell)
{
    if(pp[i].Mass <= 0.0) {return true;}
#ifdef KETJU_REGULARIZATION
    if(pp[i].KetjuIntegrated != 0) {return true;}
#endif
#ifdef SINK_PARTICLES
    if(pp[i].Type == 5) {return true;}
#endif
#ifdef SINK_CALC_DISTANCES
    if(pp[i].Type == 0 && pp[i].Min_Distance_to_Sink >= 0.0 &&
       pp[i].Min_Distance_to_Sink <= 2.0 * pp[i].KernelRadius) {return true;}
#endif
#ifdef GALSF
    if(pp[i].Type == 0 && cell != nullptr && i < ngas && cell[i].Sfr > 0.0) {return true;}
#else
    (void)ngas;
    (void)cell;
#endif
#if defined(GALSF_FB_MECHANICAL) || defined(GALSF_FB_THERMAL)
    if(pp[i].SNe_ThisTimeStep > 0.0) {return true;}
#if defined(GALSF_FB_FIRE_STELLAREVOLUTION) || defined(GALSF_RESOLVEDISM_MASS_RETURN_EVENTS)
    if(pp[i].MassReturn_ThisTimeStep > 0.0) {return true;}
#endif
#endif
    return false;
}

GIZMO_GPU_FUNCTION static inline int ws_particle_stratum_impl(int i, int ngas,
                                                              const particle_data *pp,
                                                              const gas_cell_data *cell,
                                                              integertime dti_i_in,
                                                              integertime dti_top)
{
    const int is_gas = (pp[i].Type == 0 && cell != nullptr && i < ngas) ? 1 : 0;
    const integertime dti_i = (dti_i_in > 0) ? dti_i_in : dti_top;
    int jb = 0;
    if(dti_top > dti_i && dti_i > 0) {
        const unsigned long long utop = (unsigned long long)dti_top;
        const unsigned long long ui   = (unsigned long long)dti_i;
        while(jb + 1 < WS_N_STRATA_CLASS && (ui << (jb + 1)) <= utop) {jb++;}
    }
    return (is_gas ? WS_N_STRATA_CLASS : 0) + jb;
}

GIZMO_GPU_FUNCTION static inline int ws_op_for_stratum_dev(int st)
{
    const int cls = (st >= WS_N_STRATA_CLASS) ? 1 : 0;
    const int jb  = st - cls * WS_N_STRATA_CLASS;
    return (jb == 0) ? cls : (WS_N_CLASSES + cls);
}

GIZMO_GPU_FUNCTION static inline int ws_op_slot_for_k_dev(int op, int k)
{
    if(op < WS_N_CLASSES) {return (k >= 1 && k < WS_NK_ALL) ? (k - 1) : -1;}
    if(op < WS_N_OPS_L0)  {return (k >= 0 && k < WS_NK_SUB) ? k : -1;}
    return (k >= 0 && k < WS_NL1) ? k : -1;
}

/* Solve 4x4 SPD Tikhonov normal equations (W^T W + lam I) c = W^T r via Cholesky. */
static inline bool ws_project_tikhonov4(const double w[WS_NVEC][3], const double r[3], double c_out[WS_NVEC])
{
    double G[WS_NVEC][WS_NVEC];
    double rhs[WS_NVEC];
    for(int a = 0; a < WS_NVEC; ++a) {
        rhs[a] = w[a][0]*r[0] + w[a][1]*r[1] + w[a][2]*r[2];
        for(int b = 0; b < WS_NVEC; ++b) {
            G[a][b] = w[a][0]*w[b][0] + w[a][1]*w[b][1] + w[a][2]*w[b][2]
                    + ((a == b) ? WS_TIKHONOV_LAM : 0.0);
        }
    }
    double L[WS_NVEC][WS_NVEC]{};
    for(int i = 0; i < WS_NVEC; ++i) {
        for(int j = 0; j <= i; ++j) {
            double s = G[i][j];
            for(int k = 0; k < j; ++k) {s -= L[i][k] * L[j][k];}
            if(i == j) {
                if(!(s > 0.0) || !isfinite(s)) {return false;}
                L[i][j] = sqrt(s);
            } else {
                L[i][j] = s / L[j][j];
            }
        }
    }
    double y[WS_NVEC];
    for(int i = 0; i < WS_NVEC; ++i) {
        double s = rhs[i];
        for(int k = 0; k < i; ++k) {s -= L[i][k] * y[k];}
        y[i] = s / L[i][i];
    }
    for(int i = WS_NVEC - 1; i >= 0; --i) {
        double s = y[i];
        for(int k = i + 1; k < WS_NVEC; ++k) {s -= L[k][i] * c_out[k];}
        c_out[i] = s / L[i][i];
        if(!isfinite(c_out[i])) {return false;}
    }
    return true;
}

/* Build strictly dimensionless SO(3)-invariant inputs X_in[WS_IN_DIM=40] and smooth basis WsBasis.
 * Portable GIZMO_GPU_FUNCTION shared identically by GPU inference kernels and host capture! */
GIZMO_GPU_FUNCTION static inline bool ws_extract_features_impl(int i, int ngas,
                                                               const particle_data *pp,
                                                               const gas_cell_data *cell,
                                                               integertime dti_macro,
                                                               integertime dt_nat_i,
                                                               const WsKinScales &ks,
                                                               double a, double a2inv, double a3inv,
                                                               double g_const, double tb_int,
                                                               double hubble_a, int comoving_on,
                                                               double x_in[WS_IN_DIM], WsBasis &basis)
{
    const int tp = pp[i].Type;
    if(tp < 0 || tp >= 6 || pp[i].Mass <= 0.0) {return false;}
    const bool is_gas = (tp == 0 && cell != nullptr && i < ngas);
    const double h_code = is_gas ? (double)pp[i].KernelRadius : ForceSoftening_KernelRadius_P(i, pp);
    const double h_ref_phys = DMAX(ks.h_med_type[tp] * ks.kin_atime, 1.0e-30);
    const double h_i = (h_code > 0.0) ? (h_code * a) : (1.0e-6 * h_ref_phys);
    if(!(h_i > 0.0) || !isfinite(h_i)) {return false;}

    const double m_i = (double)pp[i].Mass;
    const double rho_i = is_gas ? ((double)cell[i].Density * a3inv) : (m_i / (h_i * h_i * h_i));
    if(!(rho_i > 0.0) || !isfinite(rho_i)) {return false;}

    double a_grav[3] = {
        (double)pp[i].GravAccel[0] * a2inv,
        (double)pp[i].GravAccel[1] * a2inv,
        (double)pp[i].GravAccel[2] * a2inv
    };
#ifdef PMGRID
    a_grav[0] += (double)pp[i].GravPM[0] * a2inv;
    a_grav[1] += (double)pp[i].GravPM[1] * a2inv;
    a_grav[2] += (double)pp[i].GravPM[2] * a2inv;
#endif
    double a_tot[3] = {a_grav[0], a_grav[1], a_grav[2]};
    if(is_gas) {
        a_tot[0] += (double)cell[i].HydroAccel[0];
        a_tot[1] += (double)cell[i].HydroAccel[1];
        a_tot[2] += (double)cell[i].HydroAccel[2];
    }
    const double atot_mag = sqrt(a_tot[0]*a_tot[0] + a_tot[1]*a_tot[1] + a_tot[2]*a_tot[2]);
    const double a0 = DMAX(atot_mag, g_const * m_i / (h_i * h_i));
    const double cs = is_gas ? cell[i].effective_soundspeed() : 0.0;
    double vA = 0.0;
#ifdef MAGNETIC
    if(is_gas) {vA = cell[i].Alfven_speed();}
#endif
    /* Use particle's own physical velocity (not CoM-subtracted v_rel) so pure-ML direct-interval
     * outputs can represent v * dt in basis.w[1] with zero classical base added inside src/ml/. */
    const double v_own[3] = {
        (double)pp[i].Vel[0] / a,
        (double)pp[i].Vel[1] / a,
        (double)pp[i].Vel[2] / a
    };
    const double vown_mag = sqrt(v_own[0]*v_own[0] + v_own[1]*v_own[1] + v_own[2]*v_own[2]);
    const double v_sig = DMAX(DMAX(cs, vA), DMAX(sqrt(h_i * a0), DMAX(vown_mag, 1.0e-3 * ks.v_rms_type[tp])));
    if(!(v_sig > 0.0) || !isfinite(v_sig)) {return false;}

    const double dt_phys = (double)dti_macro * (tb_int / hubble_a);
    const double tau_step = dt_phys * v_sig / h_i;
    const double M_jump = (dt_nat_i > 0) ? ((double)dti_macro / (double)dt_nat_i) : 1.0;

    const double inv_v2 = 1.0 / (v_sig * v_sig);
    const double mag0 = atot_mag * h_i * inv_v2;
    const double mag1 = vown_mag / v_sig;

    /* Strictly orthonormal right-handed local frame (e0, e1, e2):
     *   e0 along own velocity (fallback: a_tot, then +x),
     *   e1 along perpendicular component of a_tot (fallback: orthogonalized axis),
     *   e2 = e0 x e1, w[3] = 0.
     * Eliminates degenerate/non-orthogonal basis entanglement in ws_project_tikhonov4
     * while remaining 100% SO(3)-equivariant, scale-free, and pure-ML (zero classical base). */
    double e0[3];
    if(vown_mag > 1.0e-30 * v_sig) {
        const double inv_vo = 1.0 / vown_mag;
        e0[0] = v_own[0] * inv_vo;
        e0[1] = v_own[1] * inv_vo;
        e0[2] = v_own[2] * inv_vo;
    } else if(atot_mag > 0.0) {
        const double inv_at = 1.0 / atot_mag;
        e0[0] = a_tot[0] * inv_at;
        e0[1] = a_tot[1] * inv_at;
        e0[2] = a_tot[2] * inv_at;
    } else {
        e0[0] = 1.0; e0[1] = 0.0; e0[2] = 0.0;
    }
    const double a_par = a_tot[0]*e0[0] + a_tot[1]*e0[1] + a_tot[2]*e0[2];
    const double a_perp_vec[3] = {
        a_tot[0] - a_par * e0[0],
        a_tot[1] - a_par * e0[1],
        a_tot[2] - a_par * e0[2]
    };
    const double a_perp_mag = sqrt(a_perp_vec[0]*a_perp_vec[0] +
                                   a_perp_vec[1]*a_perp_vec[1] +
                                   a_perp_vec[2]*a_perp_vec[2]);
    const double mag2 = a_perp_mag * h_i * inv_v2;
    double e1[3];
    if(a_perp_mag > 1.0e-12 * DMAX(atot_mag, 1.0e-30)) {
        const double inv_ap = 1.0 / a_perp_mag;
        e1[0] = a_perp_vec[0] * inv_ap;
        e1[1] = a_perp_vec[1] * inv_ap;
        e1[2] = a_perp_vec[2] * inv_ap;
    } else {
        const double r0 = (fabs(e0[0]) < 0.9) ? 1.0 : 0.0;
        const double r1 = (fabs(e0[0]) < 0.9) ? 0.0 : 1.0;
        const double dot_r = r0 * e0[0] + r1 * e0[1];
        double tx = r0 - dot_r * e0[0];
        double ty = r1 - dot_r * e0[1];
        double tz = -dot_r * e0[2];
        const double tn = DMAX(sqrt(tx*tx + ty*ty + tz*tz), 1.0e-30);
        e1[0] = tx / tn; e1[1] = ty / tn; e1[2] = tz / tn;
    }
    const double e2[3] = {
        e0[1]*e1[2] - e0[2]*e1[1],
        e0[2]*e1[0] - e0[0]*e1[2],
        e0[0]*e1[1] - e0[1]*e1[0]
    };
    for(int d = 0; d < 3; ++d) {
        basis.w[0][d] = e0[d];
        basis.w[1][d] = e1[d];
        basis.w[2][d] = e2[d];
        basis.w[3][d] = 0.0;
    }

    double mag3 = 0.0, mag_ag = 0.0, mag_gp = 0.0;
    double raw3[3] = {0.0, 0.0, 0.0};
#ifdef COMPUTE_JERK_IN_GRAVTREE
    raw3[0] = (double)pp[i].GravJerk[0] * a2inv * dt_phys * h_i * inv_v2;
    raw3[1] = (double)pp[i].GravJerk[1] * a2inv * dt_phys * h_i * inv_v2;
    raw3[2] = (double)pp[i].GravJerk[2] * a2inv * dt_phys * h_i * inv_v2;
#else
    if(is_gas) {
        const double inv_gp = h_i / (rho_i * v_sig * v_sig);
        raw3[0] = (double)cell[i].Gradients.Pressure[0] * a3inv / a * inv_gp;
        raw3[1] = (double)cell[i].Gradients.Pressure[1] * a3inv / a * inv_gp;
        raw3[2] = (double)cell[i].Gradients.Pressure[2] * a3inv / a * inv_gp;
    } else {
        raw3[0] = a_grav[0] * h_i * inv_v2;
        raw3[1] = a_grav[1] * h_i * inv_v2;
        raw3[2] = a_grav[2] * h_i * inv_v2;
    }
#endif
    double w3_tmp[3];
    ws_reg_vec(raw3, w3_tmp, mag3);

    double raw_ag[3] = {a_grav[0] * h_i * inv_v2, a_grav[1] * h_i * inv_v2, a_grav[2] * h_i * inv_v2};
    double w_ag[3];
    ws_reg_vec(raw_ag, w_ag, mag_ag);

    double raw_gp[3] = {0.0, 0.0, 0.0};
    double w_gp[3] = {0.0, 0.0, 0.0};
    if(is_gas) {
        const double inv_gp = h_i / (rho_i * v_sig * v_sig);
        raw_gp[0] = (double)cell[i].Gradients.Pressure[0] * a3inv / a * inv_gp;
        raw_gp[1] = (double)cell[i].Gradients.Pressure[1] * a3inv / a * inv_gp;
        raw_gp[2] = (double)cell[i].Gradients.Pressure[2] * a3inv / a * inv_gp;
        ws_reg_vec(raw_gp, w_gp, mag_gp);
    }

    /* Scale-free comoving step-displacement length scale: equals h_code for CFL<1 gas,
     * and bounds collisionless |dx| / l_disp <= O(1) strictly inside asinh's linear regime. */
    const double l_disp      = DMAX(h_code, vown_mag * dt_phys / a);
    const double l_disp_phys = l_disp * a;
    basis.h_i     = l_disp;
    basis.v_sig   = v_sig * a;
    basis.u_scale = is_gas ? DMAX((double)cell[i].InternalEnergy, 1.0e-30) : 1.0;
    basis.b_scale = is_gas ? (sqrt(4.0 * M_PI * rho_i) * v_sig * (m_i / rho_i)) : 1.0;

    /* Pack 40 strictly SO(3)-invariant, dimensionless inputs smoothly bounded to O(1) */
    auto bnd = [](double v) -> double {return tanh(0.1 * v);};
    int c = 0;
    x_in[c++] = bnd(log(tau_step + 1.0e-12));
    x_in[c++] = bnd(log(DMAX(M_jump, 1.0)));
    x_in[c++] = is_gas ? 1.0 : 0.0;
    x_in[c++] = bnd(log(h_i / h_ref_phys + 1.0e-6));
    x_in[c++] = bnd(log(mag0 + 1.0e-6));
    x_in[c++] = bnd(log(mag1 + 1.0e-6));
    x_in[c++] = bnd(log(mag2 + 1.0e-6));
    x_in[c++] = bnd(log(mag3 + 1.0e-6));
    x_in[c++] = bnd(log(mag_ag + 1.0e-6));
    x_in[c++] = bnd(log(mag_gp + 1.0e-6));
    /* Replace the 6 identically-zero orthonormal pairwise dot products (slots 10..15)
     * with w3_tmp (jerk under COMPUTE_JERK_IN_GRAVTREE, or pressure-grad/a_grav) projections
     * onto the orthonormal frame (e0, e1, e2) so raw jerk direction is never discarded. */
    x_in[c++] = basis.w[0][0]*w3_tmp[0] + basis.w[0][1]*w3_tmp[1] + basis.w[0][2]*w3_tmp[2];
    x_in[c++] = basis.w[1][0]*w3_tmp[0] + basis.w[1][1]*w3_tmp[1] + basis.w[1][2]*w3_tmp[2];
    x_in[c++] = basis.w[2][0]*w3_tmp[0] + basis.w[2][1]*w3_tmp[1] + basis.w[2][2]*w3_tmp[2];
    /* Slot 13 stores exact log(l_disp / h_code) so physical certification converts
     * learned l_disp-normalized position errors back to exact h_code units. */
    x_in[c++] = log(DMAX(l_disp / DMAX(h_code, 1.0e-30), 1.0));
    x_in[c++] = 0.0;
    x_in[c++] = 0.0;
    for(int p = 0; p < WS_NVEC; ++p) {
        x_in[c++] = basis.w[p][0]*w_ag[0] + basis.w[p][1]*w_ag[1] + basis.w[p][2]*w_ag[2];
    }
    for(int p = 0; p < WS_NVEC; ++p) {
        x_in[c++] = basis.w[p][0]*w_gp[0] + basis.w[p][1]*w_gp[1] + basis.w[p][2]*w_gp[2];
    }
    x_in[c++] = is_gas ? bnd(log(cs / v_sig + 1.0e-6)) : bnd(-13.8155);
    x_in[c++] = is_gas ? bnd(log(vA / v_sig + 1.0e-6)) : bnd(-13.8155);
    x_in[c++] = is_gas ? bnd((double)pp[i].Particle_DivVel * a2inv * h_i / v_sig) : 0.0;
    x_in[c++] = is_gas ? bnd(log(DMAX((double)cell[i].InternalEnergy, 1.0e-30) * inv_v2 + 1.0e-6)) : 0.0;
    double grho_mag = 0.0;
    if(is_gas) {
        const double gx = (double)cell[i].Gradients.Density[0];
        const double gy = (double)cell[i].Gradients.Density[1];
        const double gz = (double)cell[i].Gradients.Density[2];
        grho_mag = sqrt(gx*gx + gy*gy + gz*gz) * a3inv / a * h_i / rho_i;
    }
    x_in[c++] = is_gas ? bnd(log(grho_mag + 1.0e-6)) : bnd(-13.8155);
    x_in[c++] = is_gas ? bnd(log(rho_i / DMAX(ks.rho_geom_gas, 1.0e-30) + 1.0e-6)) : 0.0;
    const double dloga_dimless = comoving_on ? ((double)dti_macro * tb_int) : 0.0;
    x_in[c++] = (comoving_on && dloga_dimless >= 1.0e-3)
              ? bnd(log1p(dloga_dimless / 1.0e-3 - 1.0)) : 0.0;
    x_in[c++] = is_gas ? bnd(log(DMAX((double)cell[i].InternalEnergy, 1.0e-30) / DMAX(ks.u_geom_gas, 1.0e-30) + 1.0e-6)) : 0.0;

    /* 8 Wave-U1 dimensionless SO(3)-invariant dynamical curvature & rate features (slots 32..39) */
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
    {
        const double tf_scale = a3inv * (h_i * h_i) * inv_v2;
        const double tf_frob  = (double)pp[i].tidal_tensorps.frobenius_norm() * tf_scale;
        const double tf_tr    = (double)pp[i].tidal_tensorps.trace() * tf_scale;
        x_in[c++] = bnd(log(DMAX(tf_frob, 0.0) + 1.0e-6));
        x_in[c++] = bnd(tf_tr);
    }
#else
    x_in[c++] = 0.0;
    x_in[c++] = 0.0;
#endif
    if(is_gas) {
        double vg_frob2 = 0.0;
        for(int r = 0; r < 3; ++r) {
            for(int q = 0; q < 3; ++q) {
                const double gij = (double)cell[i].Gradients.Velocity[r][q] * a2inv;
                vg_frob2 += gij * gij;
            }
        }
        const double curl0 = ((double)cell[i].Gradients.Velocity[2][1] - (double)cell[i].Gradients.Velocity[1][2]) * a2inv;
        const double curl1 = ((double)cell[i].Gradients.Velocity[0][2] - (double)cell[i].Gradients.Velocity[2][0]) * a2inv;
        const double curl2 = ((double)cell[i].Gradients.Velocity[1][0] - (double)cell[i].Gradients.Velocity[0][1]) * a2inv;
        const double vort  = sqrt(curl0*curl0 + curl1*curl1 + curl2*curl2);
        x_in[c++] = bnd(log(sqrt(vg_frob2) * h_i / v_sig + 1.0e-6));
        x_in[c++] = bnd(log(vort * h_i / v_sig + 1.0e-6));
        x_in[c++] = bnd((double)cell[i].DtInternalEnergy * dt_phys / basis.u_scale);
#ifdef MAGNETIC
        double gb_frob2 = 0.0;
        for(int r = 0; r < 3; ++r) {
            for(int q = 0; q < 3; ++q) {
                const double bij = (double)cell[i].Gradients.B[r][q] * a3inv;
                gb_frob2 += bij * bij;
            }
        }
        const double b_mag  = sqrt((double)cell[i].B[0]*(double)cell[i].B[0] +
                                   (double)cell[i].B[1]*(double)cell[i].B[1] +
                                   (double)cell[i].B[2]*(double)cell[i].B[2]);
        const double dtb_m  = sqrt((double)cell[i].DtB[0]*(double)cell[i].DtB[0] +
                                   (double)cell[i].DtB[1]*(double)cell[i].DtB[1] +
                                   (double)cell[i].DtB[2]*(double)cell[i].DtB[2]);
        x_in[c++] = bnd(log(sqrt(gb_frob2) * h_i / DMAX(b_mag * a2inv, 1.0e-30) + 1.0e-6));
        x_in[c++] = bnd(log(dtb_m * dt_phys / DMAX(basis.b_scale, 1.0e-30) + 1.0e-6));
        x_in[c++] = bnd(log((vA * vA) / (cs * cs + 1.0e-30) + 1.0e-6));
#else
        x_in[c++] = 0.0;
        x_in[c++] = 0.0;
        x_in[c++] = 0.0;
#endif
    } else {
        /* Pure-ML dimensionless orthonormal-frame kinematic input features for collisionless rows
         * (zero classical base added to outputs): position inputs normalized by l_disp_phys to match
         * cx[0..1], velocity inputs aligned to (e0, e1). */
        const double tau_disp    = dt_phys * v_sig / l_disp_phys;
        const double a_par_norm  = a_par * h_i * inv_v2;
        const double a_perp_norm = a_perp_mag * h_i * inv_v2;
        x_in[c++] = ws_asinh_encode(tau_disp * mag1);
        x_in[c++] = ws_asinh_encode(0.5 * dt_phys * dt_phys * a_par / l_disp_phys);
        x_in[c++] = ws_asinh_encode(0.5 * dt_phys * dt_phys * a_perp_mag / l_disp_phys);
        x_in[c++] = ws_asinh_encode(tau_step * a_par_norm);
        x_in[c++] = ws_asinh_encode(tau_step * a_perp_norm);
        x_in[c++] = bnd(log(a + 1.0e-6));
    }
    for(int d = 0; d < WS_IN_DIM; ++d) {if(!isfinite(x_in[d])) {return false;}}
    return true;
}

static inline WsKinScales ws_pack_kin_scales(void)
{
    WsKinScales ks{};
    for(int d = 0; d < 3; ++d) {ks.v_com[d] = g_wss.v_com[d];}
    for(int t = 0; t < 6; ++t) {
        ks.v_rms_type[t] = g_wss.v_rms_type[t];
        ks.h_med_type[t] = g_wss.h_med_type[t];
    }
    ks.kin_atime    = (g_wss.kin_atime > 0.0) ? g_wss.kin_atime : 1.0;
    ks.rho_geom_gas = g_wss.rho_geom_gas;
    ks.u_geom_gas   = g_wss.u_geom_gas;
    return ks;
}

static inline bool ws_extract_features_ngas(int i, int ngas_lim,
                                            const particle_data *pp, const gas_cell_data *cell,
                                            integertime dti_macro, integertime dt_nat_i,
                                            const WsKinScales &ks,
                                            double x_in[WS_IN_DIM], WsBasis &basis)
{
    const double a     = (All.cf_atime > 0.0) ? All.cf_atime : 1.0;
    const double a2inv = (All.cf_a2inv > 0.0) ? All.cf_a2inv : 1.0;
    const double a3inv = (All.cf_a3inv > 0.0) ? All.cf_a3inv : 1.0;
    return ws_extract_features_impl(i, ngas_lim, pp, cell, dti_macro, dt_nat_i, ks,
                                    a, a2inv, a3inv, All.G, All.Timebase_interval,
                                    All.cf_hubble_a, All.ComovingIntegrationOn, x_in, basis);
}

static inline bool ws_extract_features(int i, const particle_data *pp, const gas_cell_data *cell,
                                       integertime dti_macro, integertime dt_nat_i,
                                       const WsKinScales &ks,
                                       double x_in[WS_IN_DIM], WsBasis &basis)
{
    return ws_extract_features_ngas(i, N_gas, pp, cell, dti_macro, dt_nat_i, ks, x_in, basis);
}

static void ws_compute_global_kinematics(void)
{
    double loc_d[18]{};
    long long loc_c7[7]{};
    const double inv_a = (All.cf_atime > 0.0) ? (1.0 / All.cf_atime) : 1.0;
    const double a3inv = (All.cf_a3inv > 0.0) ? All.cf_a3inv : 1.0;

    if(ws_can_run_gpu_inplace(NumPart)) {
        const particle_data *kp = P;
        const gas_cell_data *kc = CellP;
        const int ngas = N_gas;
        WsKinReduce red{};
        GIZMO_GPU_ENSURE_ALL_FRESH();
        Kokkos::parallel_reduce("ws_global_kinematics", Kokkos::RangePolicy<int>(0, NumPart),
            KOKKOS_LAMBDA(const int i, WsKinReduce &acc) {
                const int tp = kp[i].Type;
                if(tp < 0 || tp >= 6 || kp[i].Mass <= 0.0) {return;}
                const double m  = (double)kp[i].Mass;
                const double vx = (double)kp[i].Vel[0] * inv_a;
                const double vy = (double)kp[i].Vel[1] * inv_a;
                const double vz = (double)kp[i].Vel[2] * inv_a;
                acc.d[0] += m;
                acc.d[1] += m * vx;
                acc.d[2] += m * vy;
                acc.d[3] += m * vz;
                acc.d[4 + tp] += vx*vx + vy*vy + vz*vz;
                const double h = (tp == 0) ? (double)kp[i].KernelRadius : ForceSoftening_KernelRadius_P(i, kp);
                acc.d[10 + tp] += (h > 0.0) ? h : 0.0;
                acc.c[tp]++;
                if(tp == 0 && kc != nullptr && i < ngas) {
                    const double rg = (double)kc[i].Density * a3inv;
                    const double ug = (double)kc[i].InternalEnergy;
                    if(rg > 0.0 && ug > 0.0 && isfinite(rg) && isfinite(ug)) {
                        acc.d[16] += log(rg);
                        acc.d[17] += log(ug);
                        acc.c[6]++;
                    }
                }
            }, red);
        Kokkos::DefaultExecutionSpace().fence("ws_global_kinematics_done");
        for(int k = 0; k < 18; ++k) {loc_d[k]  = red.d[k];}
        for(int k = 0; k < 7;  ++k) {loc_c7[k] = red.c[k];}
    } else {
        gizmo_gpu_sync_all();
        double loc_m = 0.0, loc_mv0 = 0.0, loc_mv1 = 0.0, loc_mv2 = 0.0;
        double loc_v2[6]{}, loc_hsum[6]{};
        double loc_lrho_g = 0.0, loc_lu_g = 0.0;
        long long loc_cnt[6]{}, loc_cnt_g_th = 0;
#ifdef _OPENMP
#pragma omp parallel
        {
            double tm = 0.0, tmv0 = 0.0, tmv1 = 0.0, tmv2 = 0.0;
            double tv2[6]{}, th[6]{};
            double tlrho = 0.0, tlu = 0.0;
            long long tc[6]{}, tcg = 0;
#pragma omp for schedule(static) nowait
            for(int i = 0; i < NumPart; ++i) {
                const int tp = P[i].Type;
                if(tp < 0 || tp >= 6 || P[i].Mass <= 0.0) {continue;}
                const double m = (double)P[i].Mass;
                const double vx = (double)P[i].Vel[0] * inv_a;
                const double vy = (double)P[i].Vel[1] * inv_a;
                const double vz = (double)P[i].Vel[2] * inv_a;
                tm += m; tmv0 += m * vx; tmv1 += m * vy; tmv2 += m * vz;
                tv2[tp] += vx*vx + vy*vy + vz*vz;
                const double h = (tp == 0) ? (double)P[i].KernelRadius : ForceSoftening_KernelRadius_P(i, P);
                th[tp] += (h > 0.0) ? h : 0.0;
                tc[tp]++;
                if(tp == 0 && CellP != nullptr && i < N_gas) {
                    const double rg = (double)CellP[i].Density * a3inv;
                    const double ug = (double)CellP[i].InternalEnergy;
                    if(rg > 0.0 && ug > 0.0 && isfinite(rg) && isfinite(ug)) {
                        tlrho += log(rg);
                        tlu   += log(ug);
                        tcg++;
                    }
                }
            }
#pragma omp critical
            {
                loc_m += tm; loc_mv0 += tmv0; loc_mv1 += tmv1; loc_mv2 += tmv2;
                for(int t = 0; t < 6; ++t) {loc_v2[t] += tv2[t]; loc_hsum[t] += th[t]; loc_cnt[t] += tc[t];}
                loc_lrho_g += tlrho; loc_lu_g += tlu; loc_cnt_g_th += tcg;
            }
        }
#else
        for(int i = 0; i < NumPart; ++i) {
            const int tp = P[i].Type;
            if(tp < 0 || tp >= 6 || P[i].Mass <= 0.0) {continue;}
            const double m = (double)P[i].Mass;
            const double vx = (double)P[i].Vel[0] * inv_a;
            const double vy = (double)P[i].Vel[1] * inv_a;
            const double vz = (double)P[i].Vel[2] * inv_a;
            loc_m += m; loc_mv0 += m * vx; loc_mv1 += m * vy; loc_mv2 += m * vz;
            loc_v2[tp] += vx*vx + vy*vy + vz*vz;
            const double h = (tp == 0) ? (double)P[i].KernelRadius : ForceSoftening_KernelRadius_P(i, P);
            loc_hsum[tp] += (h > 0.0) ? h : 0.0;
            loc_cnt[tp]++;
            if(tp == 0 && CellP != nullptr && i < N_gas) {
                const double rg = (double)CellP[i].Density * a3inv;
                const double ug = (double)CellP[i].InternalEnergy;
                if(rg > 0.0 && ug > 0.0 && isfinite(rg) && isfinite(ug)) {
                    loc_lrho_g += log(rg);
                    loc_lu_g   += log(ug);
                    loc_cnt_g_th++;
                }
            }
        }
#endif
        loc_d[0] = loc_m; loc_d[1] = loc_mv0; loc_d[2] = loc_mv1; loc_d[3] = loc_mv2;
        for(int t = 0; t < 6; ++t) {loc_d[4 + t] = loc_v2[t]; loc_d[10 + t] = loc_hsum[t]; loc_c7[t] = loc_cnt[t];}
        loc_d[16] = loc_lrho_g; loc_d[17] = loc_lu_g; loc_c7[6] = loc_cnt_g_th;
    }
    double glob_d[18]{};
    long long glob_c7[7]{};
    MPI_Allreduce(loc_d, glob_d, 18, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(loc_c7, glob_c7, 7, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    const double glob_m = glob_d[0];
    if(glob_m > 0.0) {
        for(int d = 0; d < 3; ++d) {g_wss.v_com[d] = glob_d[1 + d] / glob_m;}
    }
    for(int tp = 0; tp < 6; ++tp) {
        if(glob_c7[tp] > 0) {
            const double vr = sqrt(glob_d[4 + tp] / (double)glob_c7[tp]);
            const double hm = glob_d[10 + tp] / (double)glob_c7[tp];
            g_wss.v_rms_type[tp] = (vr > 1.0e-30) ? vr : 1.0;
            g_wss.h_med_type[tp] = (hm > 1.0e-30) ? hm : 1.0;
        }
    }
    if(glob_c7[6] > 0) {
        const double rmg = exp(glob_d[16] / (double)glob_c7[6]);
        const double umg = exp(glob_d[17] / (double)glob_c7[6]);
        if(isfinite(rmg) && rmg > 1.0e-30) {g_wss.rho_geom_gas = rmg;}
        if(isfinite(umg) && umg > 1.0e-30) {g_wss.u_geom_gas   = umg;}
    }
    g_wss.kin_atime           = (All.cf_atime > 0.0) ? All.cf_atime : 1.0;
    g_wss.kin_valid_this_step = true;
    g_wss.kin_last_full_step  = g_wss.n_full_steps_seen;
}

static inline void ws_ensure_global_kinematics(void)
{
    /* Refresh once on full steps (where all NumPart are active, so O(NumPart) == O(N_active)),
     * reusing the cached physical-scale frame on intermediate substeps (zero tiny-N sweeps). */
    if(!g_wss.kin_valid_this_step ||
       (Flag_FullStep != 0 && g_wss.n_full_steps_seen != g_wss.kin_last_full_step)) {
        ws_compute_global_kinematics();
    }
}

/* Dimensionless step bounds derived directly from native dt_displacement (zero hardcoded
 * particle-type Omega splits!) and GIZMO's drift/kick quadrature table resolution. */
static bool ws_check_physical_step_bounds(integertime t0, integertime t1, double dt_disp)
{
    if(t1 <= t0) {return false;}
    const double dt_tl = (double)(t1 - t0) * All.Timebase_interval;
    /* Cap comoving macro dloga directly (decoupled from benchmark run duration log(TimeMax/TimeBegin)):
     * allow super-steps up to kMaxComovingDlogaMult * MaxSizeTimestep (explicitly exceeding the native
     * single-step cap up to K=8) while never exceeding kMaxComovingDlogaAbs (5% scale-factor change). */
    if(All.ComovingIntegrationOn) {
        constexpr double kMaxComovingDlogaAbs  = 0.05;
        constexpr double kMaxComovingDlogaMult = 8.0;
        const double max_dloga = (All.MaxSizeTimestep > 0.0)
                               ? DMIN(kMaxComovingDlogaAbs, kMaxComovingDlogaMult * All.MaxSizeTimestep)
                               : kMaxComovingDlogaAbs;
        if(dt_tl > max_dloga) {return false;}
    }
    /* dt_displacement is already the native per-type/per-region minimum
     * (MaxRMSDisplacementFac * hfac * min(dmean, Asmth[region]) / v_rms).
     * Bounding dt_tl / dt_displacement <= 16 keeps displacement within 16 * MaxRMSDisplacementFac. */
    if(dt_disp > 0.0 && std::isfinite(dt_disp) && dt_tl > 16.0 * dt_disp) {
        return false;
    }
    return true;
}

/* Global conservation invariants using CANONICAL momentum sum m_i * P[i].Vel (strictly conserved
 * under comoving expansion where P[i].Vel = a * v_pec!) and total energy KE + Eth + Egrav + Emag. */
static inline double ws_row_physical_energy(const particle_data &p, const gas_cell_data *c,
                                            double inv_a, double a3inv,
                                            double phi_delta_code, double &out_ekin)
{
    const double m  = (double)p.Mass;
    const double vx = (double)p.Vel[0] * inv_a;
    const double vy = (double)p.Vel[1] * inv_a;
    const double vz = (double)p.Vel[2] * inv_a;
    out_ekin = 0.5 * m * (vx * vx + vy * vy + vz * vz);
    double e = out_ekin;
#if defined(EVALPOTENTIAL) || defined(COMPUTE_POTENTIAL_ENERGY) || defined(OUTPUT_POTENTIAL)
    e += 0.5 * m * (double)p.Potential * inv_a;
#endif
    e += m * phi_delta_code * inv_a;
    if(c != nullptr) {
        e += m * (double)c->InternalEnergy;
#ifdef MAGNETIC
        const double rho = (double)c->Density * a3inv;
        if(rho > 0.0 && (double)c->Mass > 0.0) {
            const double b_fac = (double)c->Density / (double)c->Mass;
            const double b2    = (c->B.norm_sq() * b_fac * b_fac) * (inv_a * inv_a * inv_a * inv_a);
            e += 0.5 * (b2 / (4.0 * M_PI)) * (m / rho);
        }
#else
        (void)a3inv;
#endif
    } else {
        (void)a3inv;
    }
    return e;
}

static void ws_compute_global_invariants(double &m_tot, double p_can[3], double &p_abs,
                                         double &e_tot, double &e_abs)
{
    double loc_vec[9]{};
    const double inv_a = (All.cf_atime > 0.0) ? (1.0 / All.cf_atime) : 1.0;
#ifdef MAGNETIC
    const double a3inv = (All.cf_a3inv > 0.0) ? All.cf_a3inv : 1.0;
#endif
    if(ws_can_run_gpu_inplace(NumPart)) {
        const particle_data *kp = P;
        const gas_cell_data *kc = CellP;
        const int ngas = N_gas;
        WsInvReduce red{};
        GIZMO_GPU_ENSURE_ALL_FRESH();
        Kokkos::parallel_reduce("ws_global_invariants", Kokkos::RangePolicy<int>(0, NumPart),
            KOKKOS_LAMBDA(const int i, WsInvReduce &acc) {
                if(kp[i].Mass <= 0.0) {return;}
                const double m   = (double)kp[i].Mass;
                const double cvx = (double)kp[i].Vel[0];
                const double cvy = (double)kp[i].Vel[1];
                const double cvz = (double)kp[i].Vel[2];
                acc.v[0] += m;
                acc.v[1] += m * cvx;
                acc.v[2] += m * cvy;
                acc.v[3] += m * cvz;
                acc.v[4] += m * sqrt(cvx*cvx + cvy*cvy + cvz*cvz);
                const double vx = cvx * inv_a, vy = cvy * inv_a, vz = cvz * inv_a;
                acc.v[5] += 0.5 * m * (vx*vx + vy*vy + vz*vz);
#if defined(EVALPOTENTIAL) || defined(COMPUTE_POTENTIAL_ENERGY)
                acc.v[7] += 0.5 * m * (double)kp[i].Potential * inv_a;
#endif
                if(kp[i].Type == 0 && kc != nullptr && i < ngas) {
                    acc.v[6] += m * (double)kc[i].InternalEnergy;
#ifdef MAGNETIC
                    const double rho = (double)kc[i].Density * a3inv;
                    if(rho > 0.0) {
                        const double b2 = kc[i].Bfield().norm_sq() * (inv_a * inv_a * inv_a * inv_a);
                        acc.v[8] += 0.5 * (b2 / (4.0 * M_PI)) * (m / rho);
                    }
#endif
                }
            }, red);
        Kokkos::DefaultExecutionSpace().fence("ws_global_invariants_done");
        for(int k = 0; k < 9; ++k) {loc_vec[k] = red.v[k];}
    } else {
        gizmo_gpu_sync_all();
        double loc_m = 0.0, loc_p0 = 0.0, loc_p1 = 0.0, loc_p2 = 0.0, loc_pabs = 0.0;
        double loc_ke = 0.0, loc_eth = 0.0, loc_epot = 0.0, loc_emag = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:loc_m,loc_p0,loc_p1,loc_p2,loc_pabs,loc_ke,loc_eth,loc_epot,loc_emag)
#endif
        for(int i = 0; i < NumPart; ++i) {
            if(P[i].Mass <= 0.0) {continue;}
            const double m   = (double)P[i].Mass;
            const double cvx = (double)P[i].Vel[0];
            const double cvy = (double)P[i].Vel[1];
            const double cvz = (double)P[i].Vel[2];
            loc_m    += m;
            loc_p0   += m * cvx;
            loc_p1   += m * cvy;
            loc_p2   += m * cvz;
            loc_pabs += m * sqrt(cvx*cvx + cvy*cvy + cvz*cvz);
            const double vx = cvx * inv_a, vy = cvy * inv_a, vz = cvz * inv_a;
            loc_ke += 0.5 * m * (vx*vx + vy*vy + vz*vz);
#if defined(EVALPOTENTIAL) || defined(COMPUTE_POTENTIAL_ENERGY)
            loc_epot += 0.5 * m * (double)P[i].Potential * inv_a;
#endif
            if(P[i].Type == 0 && CellP != nullptr && i < N_gas) {
                loc_eth += m * (double)CellP[i].InternalEnergy;
#ifdef MAGNETIC
                const double rho = (double)CellP[i].Density * a3inv;
                if(rho > 0.0) {
                    const double b2 = CellP[i].Bfield().norm_sq() * (inv_a * inv_a * inv_a * inv_a);
                    loc_emag += 0.5 * (b2 / (4.0 * M_PI)) * (m / rho);
                }
#endif
            }
        }
        loc_vec[0] = loc_m; loc_vec[1] = loc_p0; loc_vec[2] = loc_p1; loc_vec[3] = loc_p2;
        loc_vec[4] = loc_pabs; loc_vec[5] = loc_ke; loc_vec[6] = loc_eth; loc_vec[7] = loc_epot; loc_vec[8] = loc_emag;
    }
    double glob_vec[9]{};
    MPI_Allreduce(loc_vec, glob_vec, 9, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    m_tot    = glob_vec[0];
    p_can[0] = glob_vec[1]; p_can[1] = glob_vec[2]; p_can[2] = glob_vec[3];
    p_abs    = glob_vec[4];
    e_tot    = glob_vec[5] + glob_vec[6] + glob_vec[7] + glob_vec[8];
    e_abs    = fabs(glob_vec[5]) + fabs(glob_vec[6]) + fabs(glob_vec[7]) + fabs(glob_vec[8]);
}

/* Append-only event-log file-position save/truncate on rollback:
 * prevents duplicate sink/SF/feedback/CBE log lines when a window rolls back after a mid-window native event. */
static void ws_collect_event_fds(FILE *fds[11])
{
    for(int k = 0; k < 11; ++k) {fds[k] = nullptr;}
#ifdef GALSF
    fds[0] = FdSfr;
#endif
#ifdef GALSF_FB_FIRE_RT_LOCALRP
    fds[1] = FdMomWinds;
#endif
#if defined(GALSF_FB_FIRE_RT_HIIHEATING) || defined(GALSF_RESOLVEDISM_PHOTOION_PER_DIRECTION)
    fds[2] = FdHIIHeating;
#endif
#ifdef GALSF_FB_MECHANICAL
    fds[3] = FdSNeFBLogFile;
#endif
#ifdef SINK_PARTICLES
    fds[4] = FdSinks;
#endif
#ifdef OUTPUT_SINK_ACCRETION_HIST
    fds[5] = FdSinkSwallowDetails;
#endif
#ifdef OUTPUT_SINK_FORMATION_PROPS
    fds[6] = FdSinkFormationDetails;
#endif
#if (defined(OUTPUT_ADDITIONAL_RUNINFO) || defined(CBE_INTEGRATOR_OUTPUT_MOREINFO)) && defined(CBE_INTEGRATOR)
    fds[7] = FdCbeDiagnostics;
#endif
#if (defined(OUTPUT_ADDITIONAL_RUNINFO) || defined(SINK_OUTPUT_MOREINFO)) && defined(SINK_PARTICLES)
    fds[8] = FdSinksDetails;
#ifdef SINK_OUTPUT_MOREINFO
    fds[9] = FdSinkMergerDetails;
#endif
#ifdef SINK_WIND_KICK
    fds[10] = FdSinkWindDetails;
#endif
#endif
}

static void ws_save_fd_positions(long saved_pos[11])
{
    FILE *fds[11];
    ws_collect_event_fds(fds);
    for(int k = 0; k < 11; ++k) {
        if(fds[k] != nullptr) {
            std::fflush(fds[k]);
            saved_pos[k] = std::ftell(fds[k]);
        } else {
            saved_pos[k] = -1L;
        }
    }
}

static void ws_restore_fd_positions(const long saved_pos[11])
{
    FILE *fds[11];
    ws_collect_event_fds(fds);
    for(int k = 0; k < 11; ++k) {
        if(fds[k] != nullptr && saved_pos[k] >= 0L) {
            std::fflush(fds[k]);
            if(std::fseek(fds[k], saved_pos[k], SEEK_SET) == 0) {
                const int fd = fileno(fds[k]);
                if(fd >= 0) {(void)ftruncate(fd, (off_t)saved_pos[k]);}
            }
        }
    }
}

/* Save single rollback checkpoint before find_timesteps() mutates state:
 * uses GPU 16-byte coalesced copy into GIZMO_KOKKOS_SHARED_SPACE when HBM headroom allows
 * (dropping 6.1s CPU copy on m13z0 to <5ms on GB200), with byte-identical host fallback. */
static bool ws_save_rollback_ckpt(void)
{
    const double t0 = MPI_Wtime();
    int ok_loc = 1;
    try {
        const bool want_gpu_ckpt = ws_can_run_gpu_inplace(NumPart);
        if(!want_gpu_ckpt) {gizmo_gpu_sync_all();}
        WsRollbackCkpt &c = g_wss.ckpt;
        c.saved_numpart = NumPart;
        c.saved_ngas    = N_gas;
        std::memcpy(&c.saved_all, &All, sizeof(All));
        c.saved_flag_fullstep       = Flag_FullStep;
        c.saved_numforceupdate      = NumForceUpdate;
        c.saved_numforceupdate_sync = NumForceUpdateAtSyncPoint;
        c.saved_glob_numforceupdate = GlobNumForceUpdate;
        c.saved_lowest_occ_glob     = LowestOccupiedTimeBinGlobal;
        std::memcpy(c.saved_timebin_active,    TimeBinActive,   sizeof(c.saved_timebin_active));
        std::memcpy(c.saved_timebin_count,     TimeBinCount,    sizeof(c.saved_timebin_count));
        std::memcpy(c.saved_timebin_count_gas, TimeBinCountGas, sizeof(c.saved_timebin_count_gas));
        c.saved_domain_reconstruct = DomainReconstructFlag;
        c.saved_tree_reconstruct   = TreeReconstructFlag;
        c.saved_tree_moments_stale = TreeMomentsStaleFlag;
        c.saved_domain_outgrown    = DomainExtentOutgrownLocal;
        c.saved_runtime_min_let    = RuntimeMinLETForeignNodes;
#ifdef GALSF
        c.saved_stars_converted    = Stars_converted;
#endif
        c.saved_gas_split          = Gas_split;
#if defined(GRAIN_FLUID) && defined(GRAIN_FLUID_PROMOTION)
        c.saved_grains_promoted    = Grains_promoted;
#endif
        c.saved_sel_rnd            = SelRnd;
        ws_save_fd_positions(c.saved_fd_pos);

        if(!c.P_buf.ensure_size((size_t)NumPart, want_gpu_ckpt) ||
           !c.CellP_buf.ensure_size((size_t)N_gas, want_gpu_ckpt)) {
            ok_loc = 0;
        } else {
            bool did_gpu_copy = false;
            if(NumPart > 0) {
                if(want_gpu_ckpt && c.P_buf.is_shared()) {
                    ws_stream_copy_gpu(c.P_buf.data(), P, (size_t)NumPart * sizeof(particle_data));
                    did_gpu_copy = true;
                } else {
                    if(want_gpu_ckpt) {gizmo_gpu_sync_all();}
                    particle_data *dst_p = c.P_buf.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                    for(int i = 0; i < NumPart; ++i) {dst_p[i] = P[i];}
                }
            }
            if(N_gas > 0) {
                if(want_gpu_ckpt && c.CellP_buf.is_shared()) {
                    ws_stream_copy_gpu(c.CellP_buf.data(), CellP, (size_t)N_gas * sizeof(gas_cell_data));
                    did_gpu_copy = true;
                } else {
                    if(want_gpu_ckpt && !did_gpu_copy) {gizmo_gpu_sync_all();}
                    gas_cell_data *dst_c = c.CellP_buf.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                    for(int i = 0; i < N_gas; ++i) {dst_c[i] = CellP[i];}
                }
            }
            if(did_gpu_copy) {
                Kokkos::DefaultExecutionSpace().fence("ws_save_ckpt_done");
            }
        }
#ifdef TURB_DRIVING
        turb_driving_save_rollback_state();
#endif
#ifdef OUTPUT_MASS_METAL_ENERGY_LEDGER
        if(!ledger_save_rollback_state()) {ok_loc = 0;}
#endif
#ifdef HYDRO_PSEUDOSPECTRAL
        gizmo_pseudospectral_save_rollback_state();
#endif
#ifdef KETJU_REGULARIZATION
        ketju_save_rollback_state();
#endif
#ifdef GALSF_RESOLVEDISM_RECORDS
        if(!single_star_records_save_rollback_state()) {ok_loc = 0;}
#endif
#ifdef CHIMES
        c.chimes_nsp   = ChimesGlobalVars.totalNumberOfSpecies;
        c.chimes_nspec = ChimesGlobalVars.N_spectra;
        c.chimes_gas_buf.resize((size_t)N_gas);
        c.chimes_abund_buf.assign((size_t)N_gas * (size_t)std::max(0, c.chimes_nsp), (ChimesFloat)0);
        c.chimes_iso_buf.assign((size_t)N_gas * (size_t)std::max(0, c.chimes_nspec), (ChimesFloat)0);
        c.chimes_g0_buf.assign((size_t)N_gas * (size_t)std::max(0, c.chimes_nspec), (ChimesFloat)0);
        c.chimes_h2_buf.assign((size_t)N_gas * (size_t)std::max(0, c.chimes_nspec), (ChimesFloat)0);
        if(N_gas > 0 && ChimesGasVars != nullptr) {
            for(int i = 0; i < N_gas; ++i) {
                c.chimes_gas_buf[(size_t)i] = ChimesGasVars[i];
                if(c.chimes_nsp > 0 && ChimesGasVars[i].abundances != nullptr) {
                    std::memcpy(&c.chimes_abund_buf[(size_t)i * (size_t)c.chimes_nsp],
                                ChimesGasVars[i].abundances, (size_t)c.chimes_nsp * sizeof(ChimesFloat));
                }
                if(c.chimes_nspec > 0) {
                    if(ChimesGasVars[i].isotropic_photon_density) {
                        std::memcpy(&c.chimes_iso_buf[(size_t)i * (size_t)c.chimes_nspec],
                                    ChimesGasVars[i].isotropic_photon_density, (size_t)c.chimes_nspec * sizeof(ChimesFloat));
                    }
                    if(ChimesGasVars[i].G0_parameter) {
                        std::memcpy(&c.chimes_g0_buf[(size_t)i * (size_t)c.chimes_nspec],
                                    ChimesGasVars[i].G0_parameter, (size_t)c.chimes_nspec * sizeof(ChimesFloat));
                    }
                    if(ChimesGasVars[i].H2_dissocJ) {
                        std::memcpy(&c.chimes_h2_buf[(size_t)i * (size_t)c.chimes_nspec],
                                    ChimesGasVars[i].H2_dissocJ, (size_t)c.chimes_nspec * sizeof(ChimesFloat));
                    }
                }
            }
        }
#endif
        c.valid = (ok_loc != 0);
    } catch(...) {
        g_wss.ckpt.valid = false;
        ok_loc = 0;
    }
    int ok_all = 0;
    MPI_Allreduce(&ok_loc, &ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!ok_all) {
        g_wss.ckpt.valid = false;
        g_wss.ckpt.P_buf.clear();
        g_wss.ckpt.CellP_buf.clear();
    } else {
        g_wss.ckpt.save_serial = g_wss.next_ckpt_save_serial++;
    }
    g_wss.wall_ckpt_s += (MPI_Wtime() - t0);
    return (ok_all != 0);
}

/* Restore single rollback checkpoint safely preserving/growing live P/CellP capacities,
 * truncating append-only event logs back to t_0, and using O(1) spatial dirty/shadow invalidation.
 * Returns false (and never restores stale state) if expected_serial mismatches or ckpt is invalid. */
static bool ws_restore_rollback_ckpt(uint64_t expected_serial)
{
    const double t0 = MPI_Wtime();
    WsRollbackCkpt &c = g_wss.ckpt;
    const int bad_loc = (expected_serial == 0ULL || !c.valid || c.save_serial != expected_serial) ? 1 : 0;
    int bad_glob = 0;
    MPI_Allreduce(&bad_loc, &bad_glob, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(bad_glob != 0) {
        if(ThisTask == 0) {
            printf("[ML_WS_STEP] FATAL: rollback ckpt save_serial mismatch (valid=%d have=%llu want=%llu)\n",
                   c.valid ? 1 : 0, (unsigned long long)c.save_serial, (unsigned long long)expected_serial);
            fflush(stdout);
        }
        g_wss.macro_active                  = false;
        g_wss.macro_all_promoted            = false;
        g_wss.exp_state_ready               = false;
        g_wss.macro_abort_pending           = false;
        g_wss.macro_local_mut_abort         = false;
        g_wss.l0_audit_forced_this_window   = false;
        g_wss.l0_hermite_epoch              = 0ULL;
        g_wss.l0_ckpt_serial                = 0ULL;
        g_wss.l0_nested_prov.clear();
        g_wss.promoted_mask.clear();
        g_wss.y_res_valid_n                 = 0;
        g_wss.l1_active                     = false;
        g_wss.l1_is_standalone              = false;
        g_wss.l1_all_promoted               = false;
        g_wss.l1_exp_state_ready            = false;
        g_wss.l1_abort_pending              = false;
        g_wss.l1_local_mut_abort            = false;
        g_wss.l1_reserved_audit_this_window = false;
        g_wss.l1_hermite_epoch              = 0ULL;
        g_wss.l1_ckpt_serial                = 0ULL;
        g_wss.l1_active_idx.clear();
        g_wss.l1_own_state.clear();
        g_wss.l1_stratum_of.clear();
        g_wss.l1_y_res.clear();
        g_wss.l1_pos_stamp++;
        if(g_wss.l1_pos_stamp == 0u) {std::fill(g_wss.l1_pos_mark.begin(), g_wss.l1_pos_mark.end(), 0u); g_wss.l1_pos_stamp = 1u;}
        g_wss.l1_endpoint_prov.clear();
        ws_sync_coexistence_overrides();
        endrun(90001099);
        return false;
    }
    gizmo_gpu_sync_all();

    /* Preserve live wallclock accumulators AND live heap capacities (All.MaxPart / All.MaxPartGas)! */
    double keep_cpu[CPU_PARTS];
    std::memcpy(keep_cpu, All.CPU_Sum, sizeof(keep_cpu));
    const double keep_last_rst   = All.TimeLastRestartFile;
    const int    live_maxpart    = All.MaxPart;
    const int    live_maxpartgas = All.MaxPartGas;

    /* Ensure live particle storage is strictly large enough (never shrink) before writing. */
    const int need_cap = std::max(std::max(c.saved_numpart, c.saved_ngas),
                                  std::max(live_maxpart, live_maxpartgas));
    int need_grow_loc = (c.saved_numpart > All.MaxPart || (c.saved_ngas > 0 && c.saved_ngas > All.MaxPartGas)) ? 1 : 0;
    int need_grow_any = 0;
    MPI_Allreduce(&need_grow_loc, &need_grow_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(need_grow_any) {
        force_treefree();
        int grow_ok_loc = 1;
        if(need_grow_loc) {
            const int target_cap = std::max(need_cap + 64, (int)(1.05 * (double)need_cap));
            if(resize_particle_storage(target_cap) != 0) {grow_ok_loc = 0;}
        }
        int grow_ok_all = 0;
        MPI_Allreduce(&grow_ok_loc, &grow_ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!grow_ok_all) {
            gizmo_request_controlled_stop(90009010, "ml_whole_state_step: rollback resize_particle_storage failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_ws_step:rollback_resize");
            return false;
        }
    }
    const int cur_maxpart    = (need_grow_loc ? All.MaxPart    : live_maxpart);
    const int cur_maxpartgas = (need_grow_loc ? All.MaxPartGas : live_maxpartgas);

    std::memcpy(&All, &c.saved_all, sizeof(All));
    std::memcpy(All.CPU_Sum, keep_cpu, sizeof(keep_cpu));
    All.TimeLastRestartFile = keep_last_rst;
    All.MaxPart             = cur_maxpart;
    All.MaxPartGas          = cur_maxpartgas;

    NumPart = c.saved_numpart;
    N_gas   = c.saved_ngas;
    const bool use_gpu_restore = ws_can_run_gpu_inplace(NumPart);
    bool did_gpu_restore = false;
    if(NumPart > 0) {
        if(use_gpu_restore && c.P_buf.is_shared()) {
            ws_stream_copy_gpu(P, c.P_buf.data(), (size_t)NumPart * sizeof(particle_data));
            did_gpu_restore = true;
        } else {
            const particle_data *src_p = c.P_buf.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for(int i = 0; i < NumPart; ++i) {P[i] = src_p[i];}
        }
    }
    if(N_gas > 0) {
        if(use_gpu_restore && c.CellP_buf.is_shared()) {
            ws_stream_copy_gpu(CellP, c.CellP_buf.data(), (size_t)N_gas * sizeof(gas_cell_data));
            did_gpu_restore = true;
        } else {
            const gas_cell_data *src_c = c.CellP_buf.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for(int i = 0; i < N_gas; ++i) {CellP[i] = src_c[i];}
        }
    }
    if(did_gpu_restore) {
        Kokkos::DefaultExecutionSpace().fence("ws_restore_ckpt_done");
    }

    ws_restore_fd_positions(c.saved_fd_pos);
    Flag_FullStep               = c.saved_flag_fullstep;
    NumForceUpdate              = c.saved_numforceupdate;
    NumForceUpdateAtSyncPoint   = c.saved_numforceupdate_sync;
    GlobNumForceUpdate          = c.saved_glob_numforceupdate;
    LowestOccupiedTimeBinGlobal = c.saved_lowest_occ_glob;
    std::memcpy(TimeBinActive,   c.saved_timebin_active,    sizeof(c.saved_timebin_active));
    std::memcpy(TimeBinCount,    c.saved_timebin_count,     sizeof(c.saved_timebin_count));
    std::memcpy(TimeBinCountGas, c.saved_timebin_count_gas, sizeof(c.saved_timebin_count_gas));
    DomainReconstructFlag     = c.saved_domain_reconstruct;
    TreeReconstructFlag       = c.saved_tree_reconstruct;
    TreeMomentsStaleFlag      = c.saved_tree_moments_stale;
    DomainExtentOutgrownLocal = c.saved_domain_outgrown;
    RuntimeMinLETForeignNodes = c.saved_runtime_min_let;
#ifdef GALSF
    Stars_converted           = c.saved_stars_converted;
#endif
    Gas_split                 = c.saved_gas_split;
#if defined(GRAIN_FLUID) && defined(GRAIN_FLUID_PROMOTION)
    Grains_promoted           = c.saved_grains_promoted;
#endif
    SelRnd                    = c.saved_sel_rnd;
#ifdef TURB_DRIVING
    turb_driving_restore_rollback_state();
#endif
#ifdef OUTPUT_MASS_METAL_ENERGY_LEDGER
    ledger_restore_rollback_state();
#endif
#ifdef HYDRO_PSEUDOSPECTRAL
    gizmo_pseudospectral_restore_rollback_state();
#endif
#ifdef KETJU_REGULARIZATION
    ketju_restore_rollback_state();
#endif
#ifdef GALSF_RESOLVEDISM_RECORDS
    {
        int ssr_ok_loc = single_star_records_restore_rollback_state() ? 1 : 0;
        int ssr_ok_all = 0;
        MPI_Allreduce(&ssr_ok_loc, &ssr_ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!ssr_ok_all) {
            gizmo_request_controlled_stop(90009011, "ml_whole_state_step: single_star_records rollback restore failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_ws_step:ssr_restore");
            return;
        }
    }
#endif
#ifdef CHIMES
    if(N_gas > 0 && ChimesGasVars != nullptr && (int)c.chimes_gas_buf.size() == N_gas) {
        for(int i = 0; i < N_gas; ++i) {
            ChimesFloat *p_ab  = ChimesGasVars[i].abundances;
            ChimesFloat *p_iso = ChimesGasVars[i].isotropic_photon_density;
            ChimesFloat *p_g0  = ChimesGasVars[i].G0_parameter;
            ChimesFloat *p_h2  = ChimesGasVars[i].H2_dissocJ;
            void        *p_hyb = ChimesGasVars[i].hybrid_data;
            ChimesGasVars[i] = c.chimes_gas_buf[(size_t)i];
            ChimesGasVars[i].abundances               = p_ab;
            ChimesGasVars[i].isotropic_photon_density = p_iso;
            ChimesGasVars[i].G0_parameter             = p_g0;
            ChimesGasVars[i].H2_dissocJ               = p_h2;
            ChimesGasVars[i].hybrid_data              = p_hyb;
            if(!ChimesGasVars[i].abundances) {
                allocate_gas_abundances_memory(&ChimesGasVars[i], &ChimesGlobalVars);
            }
            if(c.chimes_nsp > 0 && ChimesGasVars[i].abundances) {
                std::memcpy(ChimesGasVars[i].abundances,
                            &c.chimes_abund_buf[(size_t)i * (size_t)c.chimes_nsp],
                            (size_t)c.chimes_nsp * sizeof(ChimesFloat));
            }
            if(c.chimes_nspec > 0) {
                if(ChimesGasVars[i].isotropic_photon_density) {
                    std::memcpy(ChimesGasVars[i].isotropic_photon_density,
                                &c.chimes_iso_buf[(size_t)i * (size_t)c.chimes_nspec],
                                (size_t)c.chimes_nspec * sizeof(ChimesFloat));
                }
                if(ChimesGasVars[i].G0_parameter) {
                    std::memcpy(ChimesGasVars[i].G0_parameter,
                                &c.chimes_g0_buf[(size_t)i * (size_t)c.chimes_nspec],
                                (size_t)c.chimes_nspec * sizeof(ChimesFloat));
                }
                if(ChimesGasVars[i].H2_dissocJ) {
                    std::memcpy(ChimesGasVars[i].H2_dissocJ,
                                &c.chimes_h2_buf[(size_t)i * (size_t)c.chimes_nspec],
                                (size_t)c.chimes_nspec * sizeof(ChimesFloat));
                }
            }
        }
    }
#endif

    set_cosmo_factors_for_current_time();
    /* O(1) spatial dirty mark + leaf mirror (slots may have moved pre-rollback) + walk shadow invalidation */
    if(NumPart > 0) {
        gizmo_mark_kernel_radius_dirty_range(0, NumPart);
        gpu_leaf_mirror_note_slots_moved();
        host_walk_shadow_invalidate();
    }
    source_reach_map_drop();
    gizmo_full_drift_invalidate();
    gpu_particles_arena_invalidate();
    gpu_sidx_notify_owned_changed();
    reconstruct_timebins();
#ifdef BOX_SHEARING
    calc_shearing_box_pos_offset();
#endif
    domain_Decomposition(0, 0, 1, 1);
    gpu_particles_arena_invalidate();

    const bool was_modea_reject = g_wss.macro_active && g_wss.l1_active && !g_wss.l1_is_standalone;
    const int  was_l1_s         = g_wss.l1_s_idx;
    const double lost_l0_loc    = was_modea_reject ? (MPI_Wtime() - g_wss.macro_t0_wtime) : 0.0;

    g_wss.blocked_t0          = c.saved_all.Ti_Current;
    g_wss.l1_blocked_t0       = c.saved_all.Ti_Current;
    g_wss.macro_active        = false;
    g_wss.macro_all_promoted  = false;
    g_wss.exp_state_ready     = false;
    g_wss.l1_active           = false;
    g_wss.l1_is_standalone    = false;
    g_wss.l1_all_promoted     = false;
    g_wss.l1_exp_state_ready  = false;
    g_wss.l1_active_idx.clear();
    g_wss.l1_own_state.clear();
    g_wss.l1_stratum_of.clear();
    g_wss.l1_y_res.clear();
    g_wss.l1_pos_stamp++;
    if(g_wss.l1_pos_stamp == 0u) {std::fill(g_wss.l1_pos_mark.begin(), g_wss.l1_pos_mark.end(), 0u); g_wss.l1_pos_stamp = 1u;}
    g_wss.l0_nested_prov.clear();
    g_wss.l1_endpoint_prov.clear();
    g_wss.l0_audit_forced_this_window   = false;
    g_wss.l1_reserved_audit_this_window = false;
    g_wss.l0_hermite_epoch    = 0ULL;
    g_wss.l1_hermite_epoch    = 0ULL;
    g_wss.l0_ckpt_serial      = 0ULL;
    g_wss.l1_ckpt_serial      = 0ULL;
    g_wss.macro_abort_pending   = false;
    g_wss.l1_abort_pending      = false;
    g_wss.macro_local_mut_abort = false;
    g_wss.l1_local_mut_abort    = false;
    g_wss.kin_valid_this_step = false;
    g_wss.kin_last_full_step  = -1000;
    g_wss.promoted_mask.clear();
    g_wss.y_res_valid_n       = 0;
    ws_clear_k1_hermite_ids();
    c.valid = false;
    ws_sync_coexistence_overrides();
    const double dt_rest_loc = MPI_Wtime() - t0;
    g_wss.wall_restore_s += dt_rest_loc;
    double cost_loc[2] = {dt_rest_loc, lost_l0_loc + dt_rest_loc};
    double cost_max[2]{};
    MPI_Allreduce(cost_loc, cost_max, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    g_wss.ema_reject_amort_s = 0.85 * g_wss.ema_reject_amort_s + 0.15 * cost_max[0];
    if(was_modea_reject && was_l1_s >= 0 && was_l1_s < WS_NL1) {
        g_wss.l1_modea_reject_cost_ema[was_l1_s] =
            0.75 * g_wss.l1_modea_reject_cost_ema[was_l1_s] + 0.25 * cost_max[1];
    }
    return true;
}

GIZMO_GPU_FUNCTION static inline bool ws_decode_pos_vel_direct(
                                           const double *yo, const WsBasis &b,
                                           const particle_data &p0,
                                           WsResidual &r_loc)
{
    double dx[3] = {0.0, 0.0, 0.0}, dv[3] = {0.0, 0.0, 0.0};
    for(int m = 0; m < WS_NVEC; ++m) {
        const double cx = ws_asinh_decode(yo[m]);
        const double cv = ws_asinh_decode(yo[WS_NVEC + m]);
        for(int d = 0; d < 3; ++d) {
            dx[d] += cx * b.w[m][d];
            dv[d] += cv * b.w[m][d];
        }
    }
    for(int d = 0; d < 3; ++d) {
        const double xt = (double)p0.Pos[d] + dx[d] * b.h_i;
        const double vt = (double)p0.Vel[d] + dv[d] * b.v_sig;
        if(!isfinite(xt) || !isfinite(vt)) {return false;}
        r_loc.x_tgt[d] = xt;
        r_loc.v_tgt[d] = vt;
    }
    return true;
}

/* Thin core/ closing-kick phase-alignment glue (NO macro base propagator): aligns t1
 * targets with GIZMO's native do_second_halfstep_kick(tmid, t1) and keeps l1_shadow_samples
 * phase-identical. t0_row.{x,v,u,B}_base hold raw t0 state (or WS_OP_L1_POT Neural Potential
 * base when use_grav_base), so targets represent the full pure-ML interval increment. */
static bool ws_eval_macro_close(const particle_data &p_pre, const gas_cell_data &c_pre, bool has_cell,
                                const particle_data &p_end_rates, const gas_cell_data &c_end_rates,
                                integertime t0, integertime t1, integertime ti_pm_close,
                                particle_data &p_out, gas_cell_data &c_out)
{
    p_out = p_pre;
    c_out = c_pre;
    p_out.GravAccel = p_end_rates.GravAccel;
#ifdef PMGRID
    p_out.GravPM = p_end_rates.GravPM;
#endif
    if(has_cell) {
        c_out.HydroAccel       = c_end_rates.HydroAccel;
        c_out.DtInternalEnergy = c_end_rates.DtInternalEnergy;
#ifdef MAGNETIC
        c_out.DtB              = c_end_rates.DtB;
#endif
    }
    const integertime dti  = t1 - t0;
    const integertime tmid = t0 + dti / 2;
    p_out.Ti_begstep = t0;
    p_out.Ti_current = t1;
    p_out.dt_step    = dti;
    struct DriftKickTableView tables = drift_kick_table_view_host();
    struct EosTableView eos_tables   = eos_tables_view();
    int all_active[TIMEBINS];
    for(int b = 0; b < TIMEBINS; ++b) {all_active[b] = 1;}
#ifdef PMGRID
    if(ti_pm_close > 0) {
        const integertime t_pm_start = t1 - ti_pm_close / 2;
        const double dtk_pm = get_gravkick_factor(t_pm_start, t1, -1, 0);
        for(int d = 0; d < 3; ++d) {p_out.Vel[d] += p_out.GravPM[d] * dtk_pm;}
    }
#else
    (void)ti_pm_close;
#endif
    do_the_kick_impl(0, tmid, t1, t1, 1, &p_out, has_cell ? &c_out : nullptr,
                     all_active, &tables, &eos_tables, true, nullptr, false, false);
    for(int d = 0; d < 3; ++d) {
        if(!std::isfinite((double)p_out.Pos[d]) || !std::isfinite((double)p_out.Vel[d])) {return false;}
    }
    if(has_cell && (!std::isfinite((double)c_out.InternalEnergy) || c_out.InternalEnergy <= 0.0)) {return false;}
    return true;
}

static inline bool ws_eval_symp_close_dv(const particle_data &p, const double ar[3],
                                         double dtk_ex, integertime dti_sub,
                                         integertime t0_win, integertime t1_win,
                                         double dv_out[3]);

/* Exact componentwise forward-replay preimage solver (returns false -> counted as stratum discard). */
static bool ws_solve_forward_preimage(const WsCapturedT0 &t0_row, const WsEndpointRow &end_row,
                                      integertime t0, integertime t1, integertime ti_pm_close,
                                      double y_tgt[WS_OUT_DIM])
{
    const bool has_cell = (t0_row.has_cell != 0 && end_row.has_cell != 0);
    particle_data p_s{}, p_rep{};
    gas_cell_data c_s{}, c_rep{};

    bool has_pre_dv = false;
    double dv_pre[3] = {0.0, 0.0, 0.0};
    if(!has_cell && t0_row.dtk_excess != 0.0 && std::isfinite(t0_row.dtk_excess)) {
        if(!ws_eval_symp_close_dv(end_row.p_end, t0_row.a_roll, t0_row.dtk_excess, t0_row.dti_sub, t0, t1, dv_pre)) {
            return false;
        }
        has_pre_dv = true;
    }
    auto eval_close = [&](const particle_data &p_in, const gas_cell_data &c_in,
                          particle_data &p_out, gas_cell_data &c_out) -> bool {
        if(!has_pre_dv) {
            return ws_eval_macro_close(p_in, c_in, has_cell, end_row.p_end, end_row.c_end,
                                       t0, t1, ti_pm_close, p_out, c_out);
        }
        particle_data p_adj = p_in;
        for(int d = 0; d < 3; ++d) {p_adj.Vel[d] += (MyFloat)dv_pre[d];}
        return ws_eval_macro_close(p_adj, c_in, has_cell, end_row.p_end, end_row.c_end,
                                   t0, t1, ti_pm_close, p_out, c_out);
    };

    /* Minimum-image position difference using GIZMO's NEAREST_XYZ (supports BOX_LONG_* & shearing). */
    double ddx = (double)end_row.p_end.Pos[0] - t0_row.x_base[0];
    double ddy = (double)end_row.p_end.Pos[1] - t0_row.x_base[1];
    double ddz = (double)end_row.p_end.Pos[2] - t0_row.x_base[2];
    NEAREST_XYZ(ddx, ddy, ddz, -1);
    const double inv_h = 1.0 / DMAX(t0_row.basis.h_i, 1.0e-30);
    double dx_phys[3] = {ddx * inv_h, ddy * inv_h, ddz * inv_h};

    p_s = end_row.p_end;
    c_s = end_row.c_end;
    if(!eval_close(p_s, c_s, p_rep, c_rep)) {
        return false;
    }
    for(int d = 0; d < 3; ++d) {p_s.Vel[d] = end_row.p_end.Vel[d] - (p_rep.Vel[d] - end_row.p_end.Vel[d]);}
    if(has_cell) {
        c_s.InternalEnergy = end_row.c_end.InternalEnergy - (c_rep.InternalEnergy - end_row.c_end.InternalEnergy);
        if(!(c_s.InternalEnergy > 0.0) || !std::isfinite((double)c_s.InternalEnergy)) {return false;}
#ifdef MAGNETIC
        for(int d = 0; d < 3; ++d) {c_s.B[d] = end_row.c_end.B[d] - (c_rep.B[d] - end_row.c_end.B[d]);}
#endif
    }

    bool converged = false;
    const double v_sc = DMAX(t0_row.basis.v_sig, 1.0e-30);
    const double u_sc = DMAX(t0_row.basis.u_scale, 1.0e-30);
#ifdef MAGNETIC
    const double b_sc = DMAX(t0_row.basis.b_scale, 1.0e-30);
#endif
    for(int iter = 0; iter < 8; ++iter) {
        if(!eval_close(p_s, c_s, p_rep, c_rep)) {
            return false;
        }
        double max_rel = 0.0;
        for(int d = 0; d < 3; ++d) {
            const double err = fabs((double)p_rep.Vel[d] - (double)end_row.p_end.Vel[d]) / v_sc;
            if(err > max_rel) {max_rel = err;}
        }
        if(has_cell) {
            const double uerr = fabs((double)c_rep.InternalEnergy - (double)end_row.c_end.InternalEnergy) / u_sc;
            if(uerr > max_rel) {max_rel = uerr;}
#ifdef MAGNETIC
            for(int d = 0; d < 3; ++d) {
                const double berr = fabs((double)c_rep.B[d] - (double)end_row.c_end.B[d]) / b_sc;
                if(berr > max_rel) {max_rel = berr;}
            }
#endif
        }
        if(max_rel <= ((iter == 0) ? 1.0e-9 : 1.0e-8)) {converged = true; break;}
        const double alpha = (iter < 4) ? 0.8 : 0.5;
        for(int d = 0; d < 3; ++d) {p_s.Vel[d] += alpha * (end_row.p_end.Vel[d] - p_rep.Vel[d]);}
        if(has_cell) {
            c_s.InternalEnergy += alpha * (end_row.c_end.InternalEnergy - c_rep.InternalEnergy);
            if(!(c_s.InternalEnergy > 0.0) || !std::isfinite((double)c_s.InternalEnergy)) {return false;}
#ifdef MAGNETIC
            for(int d = 0; d < 3; ++d) {c_s.B[d] += alpha * (end_row.c_end.B[d] - c_rep.B[d]);}
#endif
        }
    }
    if(!converged) {return false;}

    double dxi_tgt = 0.0;
    if(has_cell) {
        if(!(c_s.InternalEnergy > 0.0) || !(t0_row.u_base > 0.0) ||
           c_s.InternalEnergy <= All.MinEgySpec) {
            return false;
        }
        dxi_tgt = log((double)c_s.InternalEnergy / t0_row.u_base);
        if(!std::isfinite(dxi_tgt)) {return false;}
    }

    double dv_dim[3];
    for(int d = 0; d < 3; ++d) {dv_dim[d] = ((double)p_s.Vel[d] - t0_row.v_base[d]) / v_sc;}
    double cx[WS_NVEC]{}, cv[WS_NVEC]{};
    if(!ws_project_tikhonov4(t0_row.basis.w, dx_phys, cx)) {return false;}
    if(!ws_project_tikhonov4(t0_row.basis.w, dv_dim,  cv)) {return false;}
    for(int m = 0; m < WS_NVEC; ++m) {y_tgt[m] = cx[m];}
    for(int m = 0; m < WS_NVEC; ++m) {y_tgt[WS_NVEC + m] = cv[m];}
    y_tgt[2 * WS_NVEC] = dxi_tgt;
#ifdef MAGNETIC
    double cb[WS_NVEC]{};
    if(has_cell) {
        double dB_dim[3];
        for(int d = 0; d < 3; ++d) {dB_dim[d] = ((double)c_s.B[d] - t0_row.B_base[d]) / b_sc;}
        if(!ws_project_tikhonov4(t0_row.basis.w, dB_dim, cb)) {return false;}
    }
    for(int m = 0; m < WS_NVEC; ++m) {y_tgt[2 * WS_NVEC + 1 + m] = cb[m];}
#endif
    for(int c = 0; c < WS_OUT_DIM; ++c) {if(!std::isfinite(y_tgt[c])) {return false;}}
    return true;
}


/* Portable GPU + OpenMP host-fallback read-only native bin pass.
 * Empty ranks (NumPart == 0) participate unconditionally in MPI_Allreduce (zero deadlock!). */
static bool ws_run_readonly_native_bins(double dt_disp)
{
    const double t0 = MPI_Wtime();
    g_wss.ro_valid_this_step = false;
    g_wss.d_ro_ti_valid      = false;
    const double dt_turb_drv =
#if defined(TURB_DRIVING) && !defined(TURB_DRIVING_UPDATE_FORCE_ON_TURBUPDATE)
        1.9 * st_return_dt_between_updates();
#else
        0.0;
#endif
    int max_bin_loc = 0;
    if(NumPart > 0) {
        if((size_t)All.MaxPart > g_wss.d_ro_cap) {
            if(g_wss.d_ro_bins) {gizmo_gpu_free_device(g_wss.d_ro_bins); g_wss.d_ro_bins = nullptr;}
            if(g_wss.d_ro_ti)   {gizmo_gpu_free_device(g_wss.d_ro_ti);   g_wss.d_ro_ti   = nullptr;}
            g_wss.d_ro_cap = 0;
            int         *nb = (int *)gizmo_gpu_alloc_device((size_t)All.MaxPart * sizeof(int), "ml_ws_ro_bins");
            integertime *nt = nb ? (integertime *)gizmo_gpu_alloc_device((size_t)All.MaxPart * sizeof(integertime), "ml_ws_ro_ti") : nullptr;
            if(nb && nt) {
                g_wss.d_ro_bins = nb;
                g_wss.d_ro_ti   = nt;
                g_wss.d_ro_cap  = (size_t)All.MaxPart;
            } else {
                if(nb) {gizmo_gpu_free_device(nb);}
                if(nt) {gizmo_gpu_free_device(nt);}
            }
        }
        std::vector<int> fb_idx;
        bool gpu_ok = false;
        if(g_wss.d_ro_bins && g_wss.d_ro_ti && (int)ActiveParticleList.size() == NumPart) {
            gpu_ok = gpu_timestep_readonly_bins(NumPart, dt_disp, dt_turb_drv,
                                                g_wss.d_ro_bins, g_wss.d_ro_ti, &max_bin_loc, fb_idx);
        }
        g_wss.h_ro_bins.assign((size_t)NumPart, 0);
        g_wss.h_ro_ti.assign((size_t)NumPart, 0);
        if(gpu_ok) {
            if(!gizmo_gpu_copy_from_device_staged(g_wss.h_ro_bins.data(), g_wss.d_ro_bins, (size_t)NumPart * sizeof(int)) ||
               !gizmo_gpu_copy_from_device_staged(g_wss.h_ro_ti.data(),   g_wss.d_ro_ti,   (size_t)NumPart * sizeof(integertime))) {
                gpu_ok = false;
                max_bin_loc = 0;
            }
        }
        if(gpu_ok) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max:max_bin_loc)
#endif
            for(size_t f = 0; f < fb_idx.size(); ++f) {
                const int idx = fb_idx[f];
                if(idx < 0 || idx >= NumPart) {continue;}
                const TimestepBinEntry e = gizmo_timestep_readonly_bin_host(idx, dt_disp, dt_turb_drv);
                g_wss.h_ro_bins[(size_t)idx] = e.bin;
                g_wss.h_ro_ti[(size_t)idx]   = e.ti;
                if(e.bin > max_bin_loc) {max_bin_loc = e.bin;}
            }
            if(fb_idx.empty()) {
                g_wss.d_ro_ti_valid = true;
            } else if(g_wss.d_ro_ti &&
                      gizmo_gpu_copy_to_device_staged(g_wss.d_ro_ti, g_wss.h_ro_ti.data(),
                                                      (size_t)NumPart * sizeof(integertime))) {
                g_wss.d_ro_ti_valid = true;
            }
        } else {
            gizmo_gpu_sync_all();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max:max_bin_loc)
#endif
            for(int idx = 0; idx < NumPart; ++idx) {
                const TimestepBinEntry e = gizmo_timestep_readonly_bin_host(idx, dt_disp, dt_turb_drv);
                g_wss.h_ro_bins[(size_t)idx] = e.bin;
                g_wss.h_ro_ti[(size_t)idx]   = e.ti;
                if(e.bin > max_bin_loc) {max_bin_loc = e.bin;}
            }
        }
#if defined(FORCE_EQUAL_TIMESTEPS) || defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
        gizmo_timestep_readonly_apply_global_clamps(
            nullptr, NumPart, dt_disp, dt_turb_drv,
            g_wss.h_ro_bins.data(), g_wss.h_ro_ti.data(), false, &max_bin_loc);
        if(g_wss.d_ro_ti_valid && g_wss.d_ro_ti &&
           !gizmo_gpu_copy_to_device_staged(g_wss.d_ro_ti, g_wss.h_ro_ti.data(),
                                            (size_t)NumPart * sizeof(integertime))) {
            g_wss.d_ro_ti_valid = false;
        }
#endif
    } else {
        g_wss.h_ro_bins.clear();
        g_wss.h_ro_ti.clear();
#if defined(FORCE_EQUAL_TIMESTEPS) || defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
        gizmo_timestep_readonly_apply_global_clamps(
            nullptr, 0, dt_disp, dt_turb_drv, nullptr, nullptr, false, &max_bin_loc);
#endif
    }
    int max_bin_glob = 0;
    MPI_Allreduce(&max_bin_loc, &max_bin_glob, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    g_wss.ro_top_bin         = max_bin_glob;
    g_wss.ro_dti_top         = (max_bin_glob > 0 && max_bin_glob < TIMEBINS)
                             ? GET_INTEGERTIME_FROM_TIMEBIN(max_bin_glob) : 0;
    g_wss.ro_valid_this_step = (g_wss.ro_dti_top > 0);
    g_wss.wall_ro_bins_s    += (MPI_Wtime() - t0);
    return g_wss.ro_valid_this_step;
}

static void ws_count_identities_global(const std::vector<WsIdentKey> &sorted_ids,
                                       std::vector<int> &glob_counts)
{
    const size_t nq = sorted_ids.size();
    std::vector<int> loc_counts(nq, 0);
    if(nq > 0 && NumPart > 0) {
        WsIdentBloom bloom{};
        for(const auto &k : sorted_ids) {bloom.insert(k);}
        bool gpu_done = false;
        if(ws_can_run_gpu_inplace(NumPart)) {
            if(nq > g_wss.d_ident_cap) {
                if(g_wss.d_ident_ids)    {gizmo_gpu_free_device(g_wss.d_ident_ids);    g_wss.d_ident_ids    = nullptr;}
                if(g_wss.d_ident_counts) {gizmo_gpu_free_device(g_wss.d_ident_counts); g_wss.d_ident_counts = nullptr;}
                g_wss.d_ident_cap = 0;
                const size_t ncap = std::max(nq, (size_t)WS_GLOB_CAP);
                WsIdentKey *nids = (WsIdentKey *)gizmo_gpu_alloc_device(ncap * sizeof(WsIdentKey), "ml_ws_ident_ids");
                int        *ncnt = nids ? (int *)gizmo_gpu_alloc_device(ncap * sizeof(int), "ml_ws_ident_cnt") : nullptr;
                if(nids && ncnt) {
                    g_wss.d_ident_ids    = nids;
                    g_wss.d_ident_counts = ncnt;
                    g_wss.d_ident_cap    = ncap;
                } else {
                    if(nids) {gizmo_gpu_free_device(nids);}
                    if(ncnt) {gizmo_gpu_free_device(ncnt);}
                }
            }
            if(!g_wss.d_ident_bloom) {
                g_wss.d_ident_bloom = (WsIdentBloom *)gizmo_gpu_alloc_device(sizeof(WsIdentBloom), "ml_ws_ident_bloom");
            }
            if(g_wss.d_ident_ids && g_wss.d_ident_counts && g_wss.d_ident_bloom &&
               gizmo_gpu_copy_to_device_staged(g_wss.d_ident_ids, sorted_ids.data(), nq * sizeof(WsIdentKey)) &&
               gizmo_gpu_copy_to_device_staged(g_wss.d_ident_bloom, &bloom, sizeof(WsIdentBloom))) {
                int *d_cnt = g_wss.d_ident_counts;
                Kokkos::parallel_for("ws_ident_zero", Kokkos::RangePolicy<size_t>(0, nq),
                    KOKKOS_LAMBDA(const size_t k) { d_cnt[k] = 0; });
                const particle_data *kp = P;
                const WsIdentKey    *d_ids = g_wss.d_ident_ids;
                const WsIdentBloom  *d_blm = g_wss.d_ident_bloom;
                const size_t n_keys = nq;
                Kokkos::parallel_for("ws_ident_count_gpu", Kokkos::RangePolicy<int>(0, NumPart),
                    KOKKOS_LAMBDA(const int i) {
                        if(kp[i].Mass <= 0.0) {return;}
                        const WsIdentKey q{(uint64_t)kp[i].ID, (uint64_t)kp[i].ID_child_number,
                                           (uint64_t)kp[i].ID_generation, (int32_t)kp[i].Type, 0};
                        if(!d_blm->maybe_contains(q)) {return;}
                        size_t lo = 0, hi = n_keys;
                        while(lo < hi) {
                            const size_t mid = lo + ((hi - lo) >> 1);
                            if(ws_ident_less(d_ids[mid], q)) {lo = mid + 1;}
                            else                             {hi = mid;}
                        }
                        if(lo < n_keys && ws_ident_eq(d_ids[lo], q)) {
                            Kokkos::atomic_inc(&d_cnt[lo]);
                        }
                    });
                Kokkos::DefaultExecutionSpace().fence("ws_ident_count_gpu_done");
                if(gizmo_gpu_copy_from_device_staged(loc_counts.data(), d_cnt, nq * sizeof(int))) {
                    gpu_done = true;
                }
            }
        }
        if(!gpu_done) {
            gizmo_gpu_sync_all();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for(int i = 0; i < NumPart; ++i) {
                if(P[i].Mass <= 0.0) {continue;}
                const WsIdentKey q{(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number,
                                   (uint64_t)P[i].ID_generation, (int32_t)P[i].Type, 0};
                if(!bloom.maybe_contains(q)) {continue;}
                auto it = std::lower_bound(sorted_ids.begin(), sorted_ids.end(), q, ws_ident_less);
                if(it != sorted_ids.end() && ws_ident_eq(*it, q)) {
                    const size_t pos = (size_t)(it - sorted_ids.begin());
#ifdef _OPENMP
#pragma omp atomic update
#endif
                    loc_counts[pos]++;
                }
            }
        }
    }
    glob_counts.assign(nq, 0);
    if(nq > 0) {
        MPI_Allreduce(loc_counts.data(), glob_counts.data(), (int)nq, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    }
}

/* Strictly O(N_sub) active-set identity uniqueness counter for L1 capture & harvest.
 * When exact_ti >= 0, counts ONLY synchronized active particles with P[i].Ti_current == exact_ti. */
static void ws_count_identities_active_global(const std::vector<WsIdentKey> &sorted_ids,
                                              std::vector<int> &glob_counts,
                                              integertime exact_ti)
{
    gizmo_gpu_sync_all();
    const size_t nq = sorted_ids.size();
    std::vector<int> loc_counts(nq, 0);
    const int n_act = (int)ActiveParticleList.size();
    if(nq > 0 && n_act > 0) {
        WsIdentBloom bloom{};
        for(const auto &k : sorted_ids) {bloom.insert(k);}
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n_act >= 2048)
#endif
        for(int a = 0; a < n_act; ++a) {
            const int i = ActiveParticleList[(size_t)a];
            if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
            if(exact_ti >= 0 && P[i].Ti_current != exact_ti) {continue;}
            const WsIdentKey q{(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number,
                               (uint64_t)P[i].ID_generation, (int32_t)P[i].Type, 0};
            if(!bloom.maybe_contains(q)) {continue;}
            auto it = std::lower_bound(sorted_ids.begin(), sorted_ids.end(), q, ws_ident_less);
            if(it != sorted_ids.end() && ws_ident_eq(*it, q)) {
                const size_t pos = (size_t)(it - sorted_ids.begin());
#ifdef _OPENMP
#pragma omp atomic update
#endif
                loc_counts[pos]++;
            }
        }
    }
    glob_counts.assign(nq, 0);
    if(nq > 0) {
        MPI_Allreduce(loc_counts.data(), glob_counts.data(), (int)nq, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    }
}

static inline int ws_l1_local_stratum(integertime dti_l1, integertime dti_i)
{
    /* Only called for strictly promoted particles (dti_i < dti_l1, i.e. jump factor >= 2x):
     * maps 2x -> 0, 4x -> 1, 8x -> 2, 16x -> 3, 32x -> 4, 64x -> 5, >=128x -> 6. */
    int jb = 0;
    if(dti_l1 > dti_i && dti_i > 0) {
        const unsigned long long ul1 = (unsigned long long)dti_l1;
        const unsigned long long ui  = (unsigned long long)dti_i;
        int lg = __builtin_clzll(ui) - __builtin_clzll(ul1);
        if((ui << lg) > ul1 && lg > 0) {lg--;}
        jb = (lg > 0) ? (lg - 1) : 0;
        if(jb >= WS_N_STRATA_L1) {jb = WS_N_STRATA_L1 - 1;}
    }
    return jb;
}

/* Single-source-of-truth 16-stratum regime mapping shared by capture, discard gate, and deployment:
 * 2 particle classes (collisionless 0..7, gas 8..15) x 8 fixed log2(dti_top / dti_i) depth buckets
 * [0..7]. Uses 1-cycle clzll instead of 64-bit integer division; keeps every sub-bin depth strictly
 * separate across certification, discard checks, and selective certified-stratum promotion. */
static inline int ws_particle_stratum(int i, integertime dti_top)
{
    const int is_gas = (P[i].Type == 0 && CellP != nullptr && i < N_gas) ? 1 : 0;
    integertime dti_i = dti_top;
    if(g_wss.ro_deferred_to_native) {
        const int tb = (int)P[i].TimeBin;
        if(tb > 0 && tb < TIMEBINS) {dti_i = GET_INTEGERTIME_FROM_TIMEBIN(tb);}
    } else if((size_t)i < g_wss.h_ro_ti.size() && g_wss.h_ro_ti[(size_t)i] > 0) {
        dti_i = g_wss.h_ro_ti[(size_t)i];
    }
    int jb = 0;
    if(dti_top > dti_i && dti_i > 0) {
        const unsigned long long utop = (unsigned long long)dti_top;
        const unsigned long long ui   = (unsigned long long)dti_i;
        jb = __builtin_clzll(ui) - __builtin_clzll(utop);
        if(jb >= WS_N_STRATA_CLASS) {
            jb = WS_N_STRATA_CLASS - 1;
        } else if((ui << jb) > utop && jb > 0) {
            jb--;
        }
    }
    return (is_gas ? WS_N_STRATA_CLASS : 0) + jb;
}

static bool ws_eval_residuals_pre_move(int k_idx, integertime dti_macro, integertime dti_top,
                                       bool classical_zero_res, uint64_t cert_cl, uint64_t cert_gas)
{
    const double t0 = MPI_Wtime();
    const bool want_gpu = ws_can_run_gpu_inplace(NumPart);
    if(!g_wss.promoted_mask.assign_val((size_t)NumPart, (uint8_t)WS_OWN_NONE, want_gpu)) {
        g_wss.y_res_valid_n = 0;
        g_wss.macro_all_promoted = false;
        g_wss.wall_prop_s += (MPI_Wtime() - t0);
        return false;
    }
    ws_clear_k1_hermite_ids();
    if(classical_zero_res) {
        g_wss.y_res_valid_n = 0;
        if(want_gpu && g_wss.promoted_mask.is_shared()) {
            const particle_data *kp = P;
            const gas_cell_data *kc = CellP;
            const int ngas = N_gas;
            uint8_t *pm = g_wss.promoted_mask.data();
            Kokkos::parallel_for("ws_prom_classical", Kokkos::RangePolicy<int>(0, NumPart),
                KOKKOS_LAMBDA(const int i) {
                    if(!ws_particle_excluded_native_only(i, ngas, kp, kc)) {pm[i] = WS_OWN_ACTIVE;}
                });
            Kokkos::DefaultExecutionSpace().fence("ws_prom_classical_done");
        } else {
            gizmo_gpu_sync_all();
            uint8_t *pm = g_wss.promoted_mask.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for(int i = 0; i < NumPart; ++i) {
                if(!ws_particle_excluded_native_only(i, N_gas, P, CellP)) {pm[i] = WS_OWN_ACTIVE;}
            }
        }
        g_wss.macro_all_promoted = true;
        g_wss.wall_prop_s += (MPI_Wtime() - t0);
        return true;
    }
    if(!g_wss.y_res_host.ensure_size((size_t)NumPart, want_gpu)) {
        g_wss.y_res_valid_n = 0;
        g_wss.promoted_mask.clear();
        g_wss.macro_all_promoted = false;
        g_wss.wall_prop_s += (MPI_Wtime() - t0);
        return false;
    }
    g_wss.y_res_valid_n = NumPart;
    ws_ensure_global_kinematics();

    const uint64_t cert_cls[WS_N_CLASSES] = {cert_cl, cert_gas};
    const int k_val = WS_K_LIST[k_idx];
    (void)k_val;
    const bool use_gpu_eval = want_gpu && g_wss.promoted_mask.is_shared() &&
                              g_wss.y_res_host.is_shared() && g_wss.d_ro_ti_valid &&
                              (g_wss.d_ro_ti != nullptr);

    std::vector<int> op_idx_host[WS_N_OPS_L0];
    int op_counts_loc[WS_N_OPS_L0]{};
    int all_prom_loc = 1;
    long long n_prom_loc = 0;
    bool gpu_compacted = false;

    if(use_gpu_eval && NumPart > 0) {
        const particle_data *kp = P;
        const gas_cell_data *kc = CellP;
        const integertime   *d_ti = g_wss.d_ro_ti;
        uint8_t *pm = g_wss.promoted_mask.data();
        const int ngas = N_gas;
        const uint64_t c0 = cert_cl, c1 = cert_gas;
        WsClassifyReduce cred{};
        Kokkos::parallel_reduce("ws_classify_gpu", Kokkos::RangePolicy<int>(0, NumPart),
            KOKKOS_LAMBDA(const int i, WsClassifyReduce &acc) {
                if(kp[i].Mass <= 0.0) {return;}
                if(ws_particle_excluded_native_only(i, ngas, kp, kc)) {acc.all_prom = 0; return;}
                const int st  = ws_particle_stratum_impl(i, ngas, kp, kc, d_ti[i], dti_top);
                const int cls = (st >= WS_N_STRATA_CLASS) ? 1 : 0;
                const int jb  = st - cls * WS_N_STRATA_CLASS;
                const int op  = ws_op_for_stratum_dev(st);
                const int sl  = ws_op_slot_for_k_dev(op, k_idx);
                const uint64_t cm = (cls == 0) ? c0 : c1;
                if(sl >= 0 && (cm & (1ULL << jb)) != 0ULL) {
                    pm[i] = WS_OWN_ACTIVE;
                    acc.n_op[op]++;
                } else {
                    acc.all_prom = 0;
                }
            }, cred);
        Kokkos::DefaultExecutionSpace().fence("ws_classify_gpu_done");
        all_prom_loc = cred.all_prom;
        bool alloc_ok = true;
        for(int op = 0; op < WS_N_OPS_L0; ++op) {
            op_counts_loc[op] = (int)cred.n_op[op];
            n_prom_loc += cred.n_op[op];
            if(cred.n_op[op] > 0 && !g_wss.d_eval_op_idx[op].ensure_size((size_t)cred.n_op[op], true)) {
                alloc_ok = false;
            }
            if(cred.n_op[op] > 0 && !g_wss.d_eval_op_idx[op].is_shared()) {
                alloc_ok = false;
            }
        }
        if(alloc_ok && n_prom_loc > 0) {
            WsBuf<int> cursors;
            if(cursors.assign_val(WS_N_OPS_L0, 0, true) && cursors.is_shared()) {
                int *d_cur = cursors.data();
                int *d_op0 = (op_counts_loc[0] > 0) ? g_wss.d_eval_op_idx[0].data() : nullptr;
                int *d_op1 = (op_counts_loc[1] > 0) ? g_wss.d_eval_op_idx[1].data() : nullptr;
                int *d_op2 = (op_counts_loc[2] > 0) ? g_wss.d_eval_op_idx[2].data() : nullptr;
                int *d_op3 = (op_counts_loc[3] > 0) ? g_wss.d_eval_op_idx[3].data() : nullptr;
                Kokkos::parallel_for("ws_compact_ops_gpu", Kokkos::RangePolicy<int>(0, NumPart),
                    KOKKOS_LAMBDA(const int i) {
                        if(pm[i] != WS_OWN_ACTIVE) {return;}
                        const int st = ws_particle_stratum_impl(i, ngas, kp, kc, d_ti[i], dti_top);
                        const int op = ws_op_for_stratum_dev(st);
                        const int p  = Kokkos::atomic_fetch_add(&d_cur[op], 1);
                        if(op == 0 && d_op0)      {d_op0[p] = i;}
                        else if(op == 1 && d_op1) {d_op1[p] = i;}
                        else if(op == 2 && d_op2) {d_op2[p] = i;}
                        else if(op == 3 && d_op3) {d_op3[p] = i;}
                    });
                Kokkos::DefaultExecutionSpace().fence("ws_compact_ops_gpu_done");
                gpu_compacted = true;
            }
            cursors.release();
        } else if(alloc_ok && n_prom_loc == 0) {
            gpu_compacted = true;
        }
    }

    if(!gpu_compacted) {
        gizmo_gpu_sync_all();
        if(NumPart > 0) {
            std::memset(g_wss.promoted_mask.data(), 0, (size_t)NumPart);
        }
        all_prom_loc = 1;
        n_prom_loc   = 0;
        for(int op = 0; op < WS_N_OPS_L0; ++op) {op_counts_loc[op] = 0;}
#ifdef _OPENMP
        const int n_thr = std::max(1, omp_get_max_threads());
        std::vector<std::vector<int>> thr_idx((size_t)(n_thr * WS_N_OPS_L0));
        uint8_t *pm = g_wss.promoted_mask.data();
#pragma omp parallel reduction(&:all_prom_loc) reduction(+:n_prom_loc)
        {
            const int tid = omp_get_thread_num();
            std::vector<int> *my_ops = &thr_idx[(size_t)(tid * WS_N_OPS_L0)];
#pragma omp for schedule(static)
            for(int i = 0; i < NumPart; ++i) {
                if(P[i].Mass <= 0.0) {continue;}
                if(ws_particle_excluded_native_only(i, N_gas, P, CellP)) {all_prom_loc = 0; continue;}
                const int st  = ws_particle_stratum(i, dti_top);
                const int cls = (st >= WS_N_STRATA_CLASS) ? 1 : 0;
                const int jb  = st - cls * WS_N_STRATA_CLASS;
                const int op  = ws_op_for_stratum(st);
                const int sl  = ws_op_slot_for_k(op, k_idx);
                if(sl >= 0 && (cert_cls[cls] & (1ULL << jb)) != 0ULL) {
                    pm[i] = WS_OWN_ACTIVE;
                    my_ops[op].push_back(i);
                    n_prom_loc++;
                } else {
                    all_prom_loc = 0;
                }
            }
        }
        for(int op = 0; op < WS_N_OPS_L0; ++op) {
            size_t tot_op = 0;
            for(int tid = 0; tid < n_thr; ++tid) {tot_op += thr_idx[(size_t)(tid * WS_N_OPS_L0 + op)].size();}
            op_idx_host[op].reserve(tot_op);
            for(int tid = 0; tid < n_thr; ++tid) {
                const auto &v = thr_idx[(size_t)(tid * WS_N_OPS_L0 + op)];
                op_idx_host[op].insert(op_idx_host[op].end(), v.begin(), v.end());
            }
            op_counts_loc[op] = (int)op_idx_host[op].size();
        }
#else
        uint8_t *pm = g_wss.promoted_mask.data();
        if(k_val >= 2) {
            op_idx_host[0].reserve((size_t)std::max(0, NumPart - N_gas));
            op_idx_host[1].reserve((size_t)std::max(0, N_gas));
        }
        for(int i = 0; i < NumPart; ++i) {
            if(P[i].Mass <= 0.0) {continue;}
            if(ws_particle_excluded_native_only(i, N_gas, P, CellP)) {all_prom_loc = 0; continue;}
            const int st  = ws_particle_stratum(i, dti_top);
            const int cls = (st >= WS_N_STRATA_CLASS) ? 1 : 0;
            const int jb  = st - cls * WS_N_STRATA_CLASS;
            const int op  = ws_op_for_stratum(st);
            const int sl  = ws_op_slot_for_k(op, k_idx);
            if(sl >= 0 && (cert_cls[cls] & (1ULL << jb)) != 0ULL) {
                pm[i] = WS_OWN_ACTIVE;
                op_idx_host[op].push_back(i);
                n_prom_loc++;
            } else {
                all_prom_loc = 0;
            }
        }
        for(int op = 0; op < WS_N_OPS_L0; ++op) {op_counts_loc[op] = (int)op_idx_host[op].size();}
#endif
    }

    long long n_prom_glob = 0;
    int all_prom_glob = 0;
    MPI_Allreduce(&n_prom_loc,   &n_prom_glob,   1, MPI_LONG_LONG, MPI_SUM,  MPI_COMM_WORLD);
    MPI_Allreduce(&all_prom_loc, &all_prom_glob, 1, MPI_INT,       MPI_LAND, MPI_COMM_WORLD);
    if(n_prom_glob <= 0) {
        g_wss.y_res_valid_n = 0;
        g_wss.promoted_mask.clear();
        g_wss.macro_all_promoted = false;
        g_wss.wall_prop_s += (MPI_Wtime() - t0);
        return false;
    }

    int need_op_loc[WS_N_OPS_L0]{}, need_op_glob[WS_N_OPS_L0]{};
    for(int op = 0; op < WS_N_OPS_L0; ++op) {need_op_loc[op] = (op_counts_loc[op] > 0) ? 1 : 0;}
    MPI_Allreduce(need_op_loc, need_op_glob, WS_N_OPS_L0, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    ml_schema_dag::SchemaModelLease leases[WS_N_OPS_L0]{};
    int has_lease_loc[WS_N_OPS_L0]{};
    int any_need = 0;
    for(int op = 0; op < WS_N_OPS_L0; ++op) {if(need_op_glob[op]) {any_need = 1;}}
    int all_req_ok_loc = any_need;
    for(int op = 0; op < WS_N_OPS_L0; ++op) {
        if(!need_op_glob[op]) {continue;}
        const int sl = ws_op_slot_for_k(op, k_idx);
        if(g_wss.op_id[op] >= 0 && sl >= 0 &&
           ml_schema_dag::acquire_lease(g_wss.op_id[op], sl, leases[op])) {
            has_lease_loc[op] = 1;
        } else {
            all_req_ok_loc = 0;
        }
    }
    int has_lease_all = 0;
    MPI_Allreduce(&all_req_ok_loc, &has_lease_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!has_lease_all) {
        for(int op = 0; op < WS_N_OPS_L0; ++op) {
            if(has_lease_loc[op]) {(void)ml_schema_dag::release_lease(leases[op], nullptr);}
        }
        g_wss.y_res_valid_n = 0;
        g_wss.promoted_mask.clear();
        g_wss.macro_all_promoted = false;
        g_wss.wall_prop_s += (MPI_Wtime() - t0);
        return false;
    }

    int all_ok_loc = 1;
    long long n_demoted_loc = 0;
    if(!g_wss.d_eval_x)       {g_wss.d_eval_x       = (double *)gizmo_gpu_alloc_device((size_t)WS_TILE_N * WS_IN_DIM * sizeof(double), "ml_ws_eval_x");}
    if(!g_wss.d_eval_y)       {g_wss.d_eval_y       = (double *)gizmo_gpu_alloc_device((size_t)WS_TILE_N * WS_OUT_DIM * sizeof(double), "ml_ws_eval_y");}
    if(!g_wss.d_eval_ood)     {g_wss.d_eval_ood     = (uint8_t *)gizmo_gpu_alloc_device((size_t)WS_TILE_N * sizeof(uint8_t), "ml_ws_eval_ood");}
    if(!g_wss.d_eval_basis)   {g_wss.d_eval_basis   = (WsBasis *)gizmo_gpu_alloc_device((size_t)WS_TILE_N * sizeof(WsBasis), "ml_ws_eval_basis");}
    if(!g_wss.d_eval_feat_ok) {g_wss.d_eval_feat_ok = (uint8_t *)gizmo_gpu_alloc_device((size_t)WS_TILE_N * sizeof(uint8_t), "ml_ws_eval_fok");}
    if(!g_wss.d_eval_all_act) {
        int *p_act = (int *)gizmo_gpu_alloc_device((size_t)TIMEBINS * sizeof(int), "ml_ws_eval_all_act");
        if(p_act) {
            int h_act[TIMEBINS];
            for(int bk = 0; bk < TIMEBINS; ++bk) {h_act[bk] = 1;}
            if(gizmo_gpu_copy_to_device_staged(p_act, h_act, (size_t)TIMEBINS * sizeof(int))) {
                g_wss.d_eval_all_act = p_act;
            } else {
                gizmo_gpu_free_device(p_act);
            }
        }
    }
    double  *d_x   = g_wss.d_eval_x;
    double  *d_y   = g_wss.d_eval_y;
    uint8_t *d_o   = g_wss.d_eval_ood;
    WsBasis *d_bas = g_wss.d_eval_basis;
    uint8_t *d_fok = g_wss.d_eval_feat_ok;
    const int *d_all_act = g_wss.d_eval_all_act;

    if(!d_x || !d_y || !d_o) {
        all_ok_loc = 0;
    } else if(NumPart > 0) {
        const bool run_gpu_tiles = gpu_compacted && d_bas && d_fok && d_all_act;

        if(run_gpu_tiles) {
            /* 100% GPU-RESIDENT INFERENCE + BASE PIPELINE: ZERO H2D/D2H TILE BOUNCE! */
            const particle_data *kp = P;
            const gas_cell_data *kc = CellP;
            const integertime   *d_ti = g_wss.d_ro_ti;
            uint8_t    *pm   = g_wss.promoted_mask.data();
            WsResidual *yres = g_wss.y_res_host.data();
            const int ngas = N_gas;
            const WsKinScales ks = ws_pack_kin_scales();
            const double a     = (All.cf_atime > 0.0) ? All.cf_atime : 1.0;
            const double a2inv = (All.cf_a2inv > 0.0) ? All.cf_a2inv : 1.0;
            const double a3inv = (All.cf_a3inv > 0.0) ? All.cf_a3inv : 1.0;
            const double g_con = All.G;
            const double tb_in = All.Timebase_interval;
            const double hub_a = All.cf_hubble_a;
            const int    comov = All.ComovingIntegrationOn;
            const double min_u = All.MinEgySpec;
            GIZMO_GPU_ENSURE_ALL_FRESH();

            for(int op = 0; op < WS_N_OPS_L0 && all_ok_loc; ++op) {
                const int n_cls = op_counts_loc[op];
                if(n_cls <= 0) {continue;}
                if(!has_lease_loc[op]) {all_ok_loc = 0; break;}
                const int cls   = op % WS_N_CLASSES;
                const int d_out = (cls == 0) ? WS_OUT_DIM_CL : WS_OUT_DIM_GAS;
                const int *d_idx_all = g_wss.d_eval_op_idx[op].data();

                for(int base = 0; base < n_cls && all_ok_loc; base += WS_TILE_N) {
                    const int n_tile = std::min(WS_TILE_N, n_cls - base);
                    const int *d_idx = d_idx_all + base;
                    const double t_ext0 = MPI_Wtime();
                    long long tile_dem_ext = 0;
                    Kokkos::parallel_reduce("ws_gpu_extract_tile", Kokkos::RangePolicy<int>(0, n_tile),
                        KOKKOS_LAMBDA(const int t, long long &dem) {
                            const int i = d_idx[t];
                            double *xi = d_x + (size_t)t * WS_IN_DIM;
                            WsBasis b_loc{};
                            if(ws_extract_features_impl(i, ngas, kp, kc, dti_macro, d_ti[i], ks,
                                                        a, a2inv, a3inv, g_con, tb_in, hub_a, comov,
                                                        xi, b_loc)) {
                                d_bas[t] = b_loc;
                                d_fok[t] = 1u;
                            } else {
                                d_fok[t] = 0u;
                                for(int d = 0; d < WS_IN_DIM; ++d) {xi[d] = 0.0;}
                                pm[i] = WS_OWN_NONE;
                                dem++;
                            }
                        }, tile_dem_ext);
                    Kokkos::DefaultExecutionSpace().fence("ws_gpu_extract_done");
                    n_demoted_loc += tile_dem_ext;

                    const double t_gpu0 = MPI_Wtime();
                    g_wss.wall_prop_ext_s += (t_gpu0 - t_ext0);
                    if(!ml_schema_dag::eval_batch_device(leases[op], d_x, d_y, d_o, (uint64_t)n_tile, 0.35, nullptr)) {
                        all_ok_loc = 0;
                        break;
                    }
                    const double t_base0 = MPI_Wtime();
                    g_wss.wall_prop_gpu_s += (t_base0 - t_gpu0);

                    long long tile_dem_base = 0;
                    if(cls == 0) {
                        /* Pure-ML direct interval GPU decode (collisionless): ZERO classical kick/drift base. */
                        Kokkos::parallel_reduce("ws_gpu_decode_direct_cl_tile", Kokkos::RangePolicy<int>(0, n_tile),
                            KOKKOS_LAMBDA(const int t, long long &dem) {
                                if(!d_fok[t]) {return;}
                                const int i = d_idx[t];
                                if(!d_o[t]) {
                                    pm[i] = WS_OWN_NONE;
                                    dem++;
                                    return;
                                }
                                const double *yo = d_y + (size_t)t * (size_t)d_out;
                                const WsBasis b  = d_bas[t];
                                WsResidual r_loc{};
                                if(ws_decode_pos_vel_direct(yo, b, kp[i], r_loc)) {
                                    r_loc.u_tgt = 0.0;
#ifdef MAGNETIC
                                    for(int d = 0; d < 3; ++d) {r_loc.B_tgt[d] = 0.0;}
#endif
                                    yres[i] = r_loc;
                                } else {
                                    pm[i] = WS_OWN_NONE;
                                    dem++;
                                }
                            }, tile_dem_base);
                    } else {
                        /* Pure-ML direct interval GPU decode (gas/mixed): ZERO classical kick/drift base. */
                        Kokkos::parallel_reduce("ws_gpu_decode_direct_tile", Kokkos::RangePolicy<int>(0, n_tile),
                            KOKKOS_LAMBDA(const int t, long long &dem) {
                                if(!d_fok[t]) {return;}
                                const int i = d_idx[t];
                                if(!d_o[t]) {
                                    pm[i] = WS_OWN_NONE;
                                    dem++;
                                    return;
                                }
                                const double *yo = d_y + (size_t)t * (size_t)d_out;
                                const WsBasis b  = d_bas[t];
                                const bool is_gas_row = (cls == 1 && kc != nullptr && i < ngas);
                                WsResidual r_loc{};
                                bool row_ok = ws_decode_pos_vel_direct(yo, b, kp[i], r_loc);
                                if(row_ok && is_gas_row) {
                                    const double dxi = ws_asinh_decode(yo[2 * WS_NVEC]);
                                    if(!isfinite(dxi) || fabs(dxi) > 1.5) {
                                        row_ok = false;
                                    } else {
                                        const double ut = (double)kc[i].InternalEnergy * exp(dxi);
                                        if(!isfinite(ut) || ut <= min_u) {
                                            row_ok = false;
                                        } else {
                                            r_loc.u_tgt = ut;
#ifdef MAGNETIC
                                            double dB[3] = {0.0, 0.0, 0.0};
                                            for(int m = 0; m < WS_NVEC; ++m) {
                                                const double cb = ws_asinh_decode(yo[2 * WS_NVEC + 1 + m]);
                                                for(int d = 0; d < 3; ++d) {dB[d] += cb * b.w[m][d];}
                                            }
                                            for(int d = 0; d < 3; ++d) {
                                                const double bt = (double)kc[i].B[d] + dB[d] * b.b_scale;
                                                if(!isfinite(bt)) {row_ok = false; break;}
                                                r_loc.B_tgt[d] = bt;
                                            }
#endif
                                        }
                                    }
                                } else if(row_ok) {
                                    r_loc.u_tgt = 0.0;
#ifdef MAGNETIC
                                    for(int d = 0; d < 3; ++d) {r_loc.B_tgt[d] = 0.0;}
#endif
                                }
                                if(row_ok) {
                                    yres[i] = r_loc;
                                } else {
                                    pm[i] = WS_OWN_NONE;
                                    dem++;
                                }
                            }, tile_dem_base);
                    }
                    Kokkos::DefaultExecutionSpace().fence("ws_gpu_decode_base_done");
                    n_demoted_loc += tile_dem_base;
                    g_wss.wall_prop_gpu_s += (MPI_Wtime() - t_base0);
                }
            }
        } else {
            /* Host-fallback tile pipeline (CPU builds / low-HBM fallback) */
            if(gpu_compacted) {
                for(int op = 0; op < WS_N_OPS_L0; ++op) {
                    const int nc = op_counts_loc[op];
                    op_idx_host[op].resize((size_t)nc);
                    if(nc > 0) {
                        std::memcpy(op_idx_host[op].data(), g_wss.d_eval_op_idx[op].data(), (size_t)nc * sizeof(int));
                    }
                }
            }
            gizmo_gpu_sync_all();
            std::vector<double>  h_x((size_t)WS_TILE_N * WS_IN_DIM);
            std::vector<double>  h_y((size_t)WS_TILE_N * WS_OUT_DIM);
            std::vector<uint8_t> h_o((size_t)WS_TILE_N);
            std::vector<uint8_t> h_feat_ok((size_t)WS_TILE_N);
            std::vector<WsBasis> h_b((size_t)WS_TILE_N);
            uint8_t    *pm   = g_wss.promoted_mask.data();
            WsResidual *yres = g_wss.y_res_host.data();

            for(int op = 0; op < WS_N_OPS_L0 && all_ok_loc; ++op) {
                const std::vector<int> &idx_vec = op_idx_host[op];
                if(idx_vec.empty()) {continue;}
                if(!has_lease_loc[op]) {all_ok_loc = 0; break;}
                const int cls   = op % WS_N_CLASSES;
                const int d_out = (cls == 0) ? WS_OUT_DIM_CL : WS_OUT_DIM_GAS;
                const int n_cls = (int)idx_vec.size();
                const WsKinScales ks_host = ws_pack_kin_scales();

                for(int base = 0; base < n_cls && all_ok_loc; base += WS_TILE_N) {
                    const int n_tile = std::min(WS_TILE_N, n_cls - base);
                    const double t_ext0 = MPI_Wtime();
                    long long tile_dem_ext = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:tile_dem_ext)
#endif
                    for(int t = 0; t < n_tile; ++t) {
                        const int i = idx_vec[(size_t)(base + t)];
                        if(ws_extract_features(i, P, CellP, dti_macro, g_wss.h_ro_ti[(size_t)i],
                                               ks_host,
                                               &h_x[(size_t)t * WS_IN_DIM], h_b[(size_t)t])) {
                            h_feat_ok[(size_t)t] = 1u;
                        } else {
                            h_feat_ok[(size_t)t] = 0u;
                            for(int d = 0; d < WS_IN_DIM; ++d) {h_x[(size_t)t * WS_IN_DIM + (size_t)d] = 0.0;}
                            pm[i] = WS_OWN_NONE;
                            tile_dem_ext++;
                        }
                    }
                    n_demoted_loc += tile_dem_ext;
                    const double t_gpu0 = MPI_Wtime();
                    g_wss.wall_prop_ext_s += (t_gpu0 - t_ext0);
                    if(!gizmo_gpu_copy_to_device_staged(d_x, h_x.data(), (size_t)n_tile * WS_IN_DIM * sizeof(double)) ||
                       !ml_schema_dag::eval_batch_device(leases[op], d_x, d_y, d_o, (uint64_t)n_tile, 0.35, nullptr) ||
                       !gizmo_gpu_copy_from_device_staged(h_y.data(), d_y, (size_t)n_tile * (size_t)d_out * sizeof(double)) ||
                       !gizmo_gpu_copy_from_device_staged(h_o.data(), d_o, (size_t)n_tile * sizeof(uint8_t))) {
                        all_ok_loc = 0;
                        break;
                    }
                    const double t_base0 = MPI_Wtime();
                    g_wss.wall_prop_gpu_s += (t_base0 - t_gpu0);
                    long long tile_dem_base = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:tile_dem_base)
#endif
                    for(int t = 0; t < n_tile; ++t) {
                        const int i = idx_vec[(size_t)(base + t)];
                        if(!h_feat_ok[(size_t)t]) {continue;}
                        if(!h_o[(size_t)t]) {
                            pm[i] = WS_OWN_NONE;
                            tile_dem_base++;
                            continue;
                        }
                        const double *yo = &h_y[(size_t)t * (size_t)d_out];
                        const WsBasis &b = h_b[(size_t)t];
                        WsResidual &r = yres[i];
                        const bool is_gas_row = (cls == 1 && CellP != nullptr && i < N_gas);
                        bool row_ok = ws_decode_pos_vel_direct(yo, b, P[i], r);
                        if(row_ok && is_gas_row) {
                            const double dxi = ws_asinh_decode(yo[2 * WS_NVEC]);
                            if(!std::isfinite(dxi) || fabs(dxi) > 1.5) {
                                row_ok = false;
                            } else {
                                const double ut = (double)CellP[i].InternalEnergy * exp(dxi);
                                if(!std::isfinite(ut) || ut <= All.MinEgySpec) {
                                    row_ok = false;
                                } else {
                                    r.u_tgt = ut;
#ifdef MAGNETIC
                                    double dB[3] = {0.0, 0.0, 0.0};
                                    for(int m = 0; m < WS_NVEC; ++m) {
                                        const double cb = ws_asinh_decode(yo[2 * WS_NVEC + 1 + m]);
                                        for(int d = 0; d < 3; ++d) {dB[d] += cb * b.w[m][d];}
                                    }
                                    for(int d = 0; d < 3; ++d) {
                                        const double bt = (double)CellP[i].B[d] + dB[d] * b.b_scale;
                                        if(!std::isfinite(bt)) {row_ok = false; break;}
                                        r.B_tgt[d] = bt;
                                    }
#endif
                                }
                            }
                        } else if(row_ok) {
                            r.u_tgt = 0.0;
#ifdef MAGNETIC
                            for(int d = 0; d < 3; ++d) {r.B_tgt[d] = 0.0;}
#endif
                        }
                        if(!row_ok) {
                            pm[i] = WS_OWN_NONE;
                            tile_dem_base++;
                        }
                    }
                    n_demoted_loc += tile_dem_base;
                    g_wss.wall_prop_base_s += (MPI_Wtime() - t_base0);
                }
            }
        }
        g_wss.n_ood_demoted_tot += n_demoted_loc;
    }
    for(int op = 0; op < WS_N_OPS_L0; ++op) {
        if(has_lease_loc[op]) {(void)ml_schema_dag::release_lease(leases[op], nullptr);}
    }

    long long n_demoted_glob = 0;
    MPI_Allreduce(&n_demoted_loc, &n_demoted_glob, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if(n_demoted_glob > 0 && n_prom_glob > 0 && (double)n_demoted_glob > 0.10 * (double)n_prom_glob) {
        /* Live OOD drift spike: reset capture backoff to allow throttled retraining probes. */
        g_wss.cap_backoff_gap[k_idx] = 1;
        g_wss.next_cap_full_step[k_idx] = 0;
    }

    int all_ok_glob = 0;
    MPI_Allreduce(&all_ok_loc, &all_ok_glob, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(all_ok_glob) {
        long long final_prom_loc = 0;
        int final_all_loc = 1;
        int first_prom_i = NumPart;
        int first_top_prom_i = NumPart;
        if(use_gpu_eval && NumPart > 0) {
            const particle_data *kp = P;
            const gas_cell_data *kc = CellP;
            const integertime   *d_ti = g_wss.d_ro_ti;
            const uint8_t       *pm = g_wss.promoted_mask.data();
            const int ngas = N_gas;
            WsFinalPromReduce fred{};
            Kokkos::parallel_reduce("ws_final_prom_gpu", Kokkos::RangePolicy<int>(0, NumPart),
                KOKKOS_LAMBDA(const int i, WsFinalPromReduce &acc) {
                    if(kp[i].Mass <= 0.0) {return;}
                    if(ws_particle_excluded_native_only(i, ngas, kp, kc)) {acc.all_prom = 0; return;}
                    if(pm[i] != WS_OWN_NONE) {
                        if(i < acc.first_prom) {acc.first_prom = i;}
                        if(i < acc.first_top_prom && d_ti[i] == dti_top) {acc.first_top_prom = i;}
                        acc.n_prom++;
                    } else {
                        acc.all_prom = 0;
                    }
                }, fred);
            Kokkos::DefaultExecutionSpace().fence("ws_final_prom_gpu_done");
            final_prom_loc   = fred.n_prom;
            final_all_loc    = fred.all_prom;
            first_prom_i     = fred.first_prom;
            first_top_prom_i = fred.first_top_prom;
        } else {
            const uint8_t *pm = g_wss.promoted_mask.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:final_prom_loc) reduction(&:final_all_loc) reduction(min:first_prom_i,first_top_prom_i)
#endif
            for(int i = 0; i < NumPart; ++i) {
                if(P[i].Mass <= 0.0) {continue;}
                if(ws_particle_excluded_native_only(i, N_gas, P, CellP)) {final_all_loc = 0; continue;}
                if(pm[i] != WS_OWN_NONE) {
                    if(i < first_prom_i) {first_prom_i = i;}
                    if(i < first_top_prom_i && g_wss.h_ro_ti[(size_t)i] == dti_top) {first_top_prom_i = i;}
                    final_prom_loc++;
                } else {
                    final_all_loc = 0;
                }
            }
        }
        if(first_prom_i >= NumPart)     {first_prom_i = -1;}
        if(first_top_prom_i >= NumPart) {first_top_prom_i = -1;}
        long long final_prom_glob = 0;
        int final_all_glob = 0;
        MPI_Allreduce(&final_prom_loc, &final_prom_glob, 1, MPI_LONG_LONG, MPI_SUM,  MPI_COMM_WORLD);
        MPI_Allreduce(&final_all_loc,  &final_all_glob,  1, MPI_INT,       MPI_LAND, MPI_COMM_WORLD);
#ifdef PMGRID
        if(final_all_glob && g_wss.ti_pm_nat_at_t0 > 0 && g_wss.ti_pm_nat_at_t0 < dti_macro) {
            if(final_prom_glob <= 1) {
                all_ok_glob = 0;
            } else {
                const int cand_top = (first_top_prom_i >= 0) ? ThisTask : NTask;
                int anchor_rank = NTask;
                MPI_Allreduce(&cand_top, &anchor_rank, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
                int anchor_idx = first_top_prom_i;
                if(anchor_rank >= NTask) {
                    const int cand_any = (first_prom_i >= 0) ? ThisTask : NTask;
                    MPI_Allreduce(&cand_any, &anchor_rank, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
                    anchor_idx = first_prom_i;
                }
                if(ThisTask == anchor_rank && anchor_idx >= 0) {
                    g_wss.promoted_mask[(size_t)anchor_idx] = WS_OWN_NONE;
                }
                final_prom_glob--;
                final_all_glob = 0;
            }
        }
#endif
        if(final_prom_glob <= 0) {all_ok_glob = 0;}
        all_prom_glob = final_all_glob;
    }
#ifdef HERMITE_INTEGRATION
    if(all_ok_glob && k_val == 1) {
        std::vector<WsIdentKey> loc_ids;
        for(int i = 0; i < NumPart; ++i) {
            if(g_wss.promoted_mask[(size_t)i] != WS_OWN_NONE && P[i].Mass > 0.0) {
                loc_ids.push_back({(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number,
                                   (uint64_t)P[i].ID_generation, (int32_t)P[i].Type, 0});
            }
        }
        const int nb_loc = (int)(loc_ids.size() * sizeof(WsIdentKey));
        std::vector<int> rcnt(NTask, 0), rdisp(NTask, 0);
        MPI_Allgather(&nb_loc, 1, MPI_INT, rcnt.data(), 1, MPI_INT, MPI_COMM_WORLD);
        int tot_b = 0;
        for(int r = 0; r < NTask; ++r) {rdisp[r] = tot_b; tot_b += rcnt[r];}
        if(tot_b > 0) {
            g_wss.k1_hermite_ids.resize((size_t)tot_b / sizeof(WsIdentKey));
            MPI_Allgatherv(loc_ids.empty() ? nullptr : loc_ids.data(), nb_loc, MPI_BYTE,
                           g_wss.k1_hermite_ids.data(), rcnt.data(), rdisp.data(), MPI_BYTE, MPI_COMM_WORLD);
            std::sort(g_wss.k1_hermite_ids.begin(), g_wss.k1_hermite_ids.end(), ws_ident_less);
            g_wss.k1_hermite_ids.erase(
                std::unique(g_wss.k1_hermite_ids.begin(), g_wss.k1_hermite_ids.end(), ws_ident_eq),
                g_wss.k1_hermite_ids.end());
            g_wss.k1_hermite_bloom = WsIdentBloom{};
            for(const auto &k : g_wss.k1_hermite_ids) {g_wss.k1_hermite_bloom.insert(k);}
        }
    }
#endif
    if(!all_ok_glob) {
        g_wss.y_res_valid_n = 0;
        g_wss.promoted_mask.clear();
        ws_clear_k1_hermite_ids();
        g_wss.macro_all_promoted = false;
    } else {
        g_wss.macro_all_promoted = (all_prom_glob != 0);
    }
    g_wss.wall_prop_s += (MPI_Wtime() - t0);
    return (all_ok_glob != 0);
}

static uint64_t ws_compute_required_strata_mask(integertime dti_top)
{
    uint64_t req_loc = 0ULL;
    double sub_work_loc[WS_N_STRATA]{};
    const bool use_native_tb = g_wss.ro_deferred_to_native;
    if(ws_can_run_gpu_inplace(NumPart) &&
       (use_native_tb || (g_wss.d_ro_ti_valid && g_wss.d_ro_ti != nullptr))) {
        const particle_data *kp = P;
        const gas_cell_data *kc = CellP;
        const integertime   *d_ti = use_native_tb ? nullptr : g_wss.d_ro_ti;
        const int ngas = N_gas;
        WsStrataReduce sred{};
        Kokkos::parallel_reduce("ws_req_strata_gpu", Kokkos::RangePolicy<int>(0, NumPart),
            KOKKOS_LAMBDA(const int i, WsStrataReduce &acc) {
                if(ws_particle_excluded_native_only(i, ngas, kp, kc)) {return;}
                integertime dti_i = dti_top;
                if(use_native_tb) {
                    const int tb = (int)kp[i].TimeBin;
                    if(tb > 0 && tb < TIMEBINS) {dti_i = GET_INTEGERTIME_FROM_TIMEBIN(tb);}
                } else if(d_ti[i] > 0) {
                    dti_i = d_ti[i];
                }
                const int st = ws_particle_stratum_impl(i, ngas, kp, kc, dti_i, dti_top);
                acc.req |= (1ULL << st);
                if((st % WS_N_STRATA_CLASS) > 0) {
                    if(dti_i > 0 && dti_top > dti_i) {
                        acc.work[st] += (double)(dti_top / dti_i) - 1.0;
                    }
                } else {
                    acc.work[st] += 1.0;
                }
            }, sred);
        Kokkos::DefaultExecutionSpace().fence("ws_req_strata_gpu_done");
        req_loc = sred.req;
        for(int s = 0; s < WS_N_STRATA; ++s) {sub_work_loc[s] = sred.work[s];}
    } else {
        gizmo_gpu_sync_all();
#ifdef _OPENMP
#pragma omp parallel reduction(|:req_loc)
        {
            double thr_w[WS_N_STRATA]{};
#pragma omp for schedule(static) nowait
            for(int i = 0; i < NumPart; ++i) {
                if(ws_particle_excluded_native_only(i, N_gas, P, CellP)) {continue;}
                const int st = ws_particle_stratum(i, dti_top);
                req_loc |= (1ULL << st);
                if((st % WS_N_STRATA_CLASS) > 0) {
                    integertime dti_i = dti_top;
                    if(use_native_tb) {
                        const int tb = (int)P[i].TimeBin;
                        if(tb > 0 && tb < TIMEBINS) {dti_i = GET_INTEGERTIME_FROM_TIMEBIN(tb);}
                    } else if((size_t)i < g_wss.h_ro_ti.size() && g_wss.h_ro_ti[(size_t)i] > 0) {
                        dti_i = g_wss.h_ro_ti[(size_t)i];
                    }
                    if(dti_i > 0 && dti_top > dti_i) {
                        thr_w[st] += (double)(dti_top / dti_i) - 1.0;
                    }
                } else {
                    thr_w[st] += 1.0;
                }
            }
#pragma omp critical
            {
                for(int s = 0; s < WS_N_STRATA; ++s) {sub_work_loc[s] += thr_w[s];}
            }
        }
#else
        for(int i = 0; i < NumPart; ++i) {
            if(ws_particle_excluded_native_only(i, N_gas, P, CellP)) {continue;}
            const int st = ws_particle_stratum(i, dti_top);
            req_loc |= (1ULL << st);
            if((st % WS_N_STRATA_CLASS) > 0) {
                integertime dti_i = dti_top;
                if(use_native_tb) {
                    const int tb = (int)P[i].TimeBin;
                    if(tb > 0 && tb < TIMEBINS) {dti_i = GET_INTEGERTIME_FROM_TIMEBIN(tb);}
                } else if((size_t)i < g_wss.h_ro_ti.size() && g_wss.h_ro_ti[(size_t)i] > 0) {
                    dti_i = g_wss.h_ro_ti[(size_t)i];
                }
                if(dti_i > 0 && dti_top > dti_i) {
                    sub_work_loc[st] += (double)(dti_top / dti_i) - 1.0;
                }
            } else {
                sub_work_loc[st] += 1.0;
            }
        }
#endif
    }
    uint64_t req_glob = 0ULL;
    MPI_Allreduce(&req_loc, &req_glob, 1, MPI_UNSIGNED_LONG_LONG, MPI_BOR, MPI_COMM_WORLD);
    MPI_Allreduce(sub_work_loc, g_wss.last_sub_work, WS_N_STRATA, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return req_glob;
}

/* Check whether top-bin operators (jb==0) are certified for all populated classes at window index k_prev. */
static bool ws_top_certified_for_k(int k_prev, uint64_t req_strata_glob)
{
    if(k_prev < 1 || k_prev >= WS_NK_ALL) {return false;}
    bool any_cls = false;
    for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
        const uint64_t req_c = ws_class_req_mask(req_strata_glob, cls);
        if((req_c & 1ULL) == 0ULL) {continue;}
        any_cls = true;
        const int sl = ws_op_slot_for_k(cls, k_prev);
        if(g_wss.op_id[cls] < 0 || sl < 0) {return false;}
        uint64_t pgen = 0, pcm = 0, ptok = 0;
        if(!ml_schema_dag::get_slot_published_info(g_wss.op_id[cls], sl, pgen, pcm, ptok) ||
           pgen == 0 || (pcm & 1ULL) != 1ULL || ws_slot_is_retired(cls, k_prev, pgen)) {
            return false;
        }
    }
    return any_cls;
}

/* Open aligned capture slots using the SAVED pre-find_timesteps PM sync & native PM step! */
static void ws_open_capture_slots(double dt_disp)
{
    const double t_start = MPI_Wtime();
    if(!g_wss.ro_valid_this_step || g_wss.ro_dti_top <= 0) {return;}
    const integertime t0 = All.Ti_Current;
    const integertime dti_top = g_wss.ro_dti_top;
    const bool pm_synced_t0   = g_wss.pm_synced_at_t0;
    const integertime ti_pm_nat = g_wss.ti_pm_nat_at_t0;

    /* Synchronize per-(op, k) pending DAG status across all ranks unconditionally (only owner_rank
     * tracks dag_active) so all ranks agree identically before skipping redundant capture windows. */
    int pending_loc[WS_N_OPS_L0 * WS_NK_ALL]{}, pending_glob[WS_N_OPS_L0 * WS_NK_ALL]{};
    for(int op = 0; op < WS_N_OPS_L0; ++op) {
        if(g_wss.op_id[op] < 0) {continue;}
        for(int k = 0; k < WS_NK_ALL; ++k) {
            const int sl = ws_op_slot_for_k(op, k);
            if(sl >= 0) {
                pending_loc[op * WS_NK_ALL + k] =
                    ml_schema_dag::slot_has_pending_work(g_wss.op_id[op], sl) ? 1 : 0;
            }
        }
    }
    MPI_Allreduce(pending_loc, pending_glob, WS_N_OPS_L0 * WS_NK_ALL, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    /* Collective heuristic wallclock capture throttle (consistent epoch from register; broadcast
     * rank-0 All.CPU_Sum[CPU_SNAPSHOT] delta unconditionally across all ranks). */
    double snap_delta = (ThisTask == 0) ? (All.CPU_Sum[CPU_SNAPSHOT] - g_wss.cpu_snap_at_register) : 0.0;
    MPI_Bcast(&snap_delta, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    const double ml_tot_loc = g_wss.wall_ro_bins_s + g_wss.wall_prop_s + g_wss.wall_ckpt_s +
                              g_wss.wall_item1_s + g_wss.wall_restore_s + g_wss.wall_capture_s +
                              g_wss.wall_pm_track_s;
    const double exio_non_ml_loc = DMAX(0.0, (MPI_Wtime() - g_wss.t_register_wtime) - snap_delta - ml_tot_loc);
    double cap_t_loc[4] = {DMAX(0.0, g_wss.wall_capture_s - std::min(g_wss.wall_cap_boot_s, WS_CAP_BOOT_MAX_S)),
                           exio_non_ml_loc, g_wss.wall_capture_s, g_wss.wall_cap_boot_s};
    double cap_t_glob[4]{};
    MPI_Allreduce(cap_t_loc, cap_t_glob, 4, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    /* Shared Law 2 steady-state capture budget (L0 + L1 + potential seed combined); the per-slot
     * cost estimate uses raw (non-exempt) capture time so boot exemption never under-prices slots. */
    const double l0_cap_lim = WS_CAP_COMBINED_FRAC * cap_t_glob[1];
    const double est_slot_cap_s = (g_wss.n_cap_harvests_done > 0)
                                ? (cap_t_glob[2] / (double)g_wss.n_cap_harvests_done) : 0.10;
    int n_active_slots = 0;
    for(int k = 0; k < WS_NK_ALL; ++k) {if(g_wss.cap_slots[k].active) {n_active_slots++;}}

    const uint64_t req_strata_glob = g_wss.req_strata_valid_this_step
                                   ? g_wss.last_req_strata
                                   : ws_compute_required_strata_mask(dti_top);

    /* Check which K slots want to open at t_0 so all share ONE candidate identity-uniqueness scan.
     * Staged capture ladder: K in {1, 2, 4} eligible immediately; K=8 opens only after K=4 top-bin
     * certifies; K=16 opens only after K=8 top-bin certifies. */
    bool want_open[WS_NK_ALL]{};
    bool any_open = false;
    bool any_open_kge1 = false;
    int n_new_admitted = 0;
    for(int k = 0; k < WS_NK_ALL; ++k) {
        if(g_wss.cap_slots[k].active) {continue;}
        const int K = WS_K_LIST[k];
        if(K == 8  && !ws_top_certified_for_k(2, req_strata_glob)) {continue;}
        if(K == 16 && !ws_top_certified_for_k(3, req_strata_glob)) {continue;}
        if(dti_top > TIMEBASE / (integertime)K) {continue;}
        const integertime dti_macro = (integertime)K * dti_top;
#ifdef SUPER_TIMESTEP_DIFFUSION
        if(!g_wss.sts_boundary_at_t0) {continue;}
        const bool sts_block_gas = (All.TotN_gas > 0 && dti_macro > g_wss.sts_min_gas_ro_ti_at_t0);
        if(K >= 2 && sts_block_gas) {continue;}
#else
        const bool sts_block_gas = false;
#endif
        bool need_any_cls = false;
        bool ret_exempt   = false;
        unsigned int ret_ops_mask = 0u;
        for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
            if(cls == 1 && sts_block_gas) {continue;}
            const uint64_t req_c = ws_class_req_mask(req_strata_glob, cls);
            const int op = (K == 1) ? (WS_N_CLASSES + cls) : cls;
            const uint64_t req_op = (K == 1) ? ((req_c >> 1) & 0x7FULL) : (req_c & 1ULL);
            const int sl = ws_op_slot_for_k(op, k);
            if(req_op == 0ULL || g_wss.op_id[op] < 0 || sl < 0) {continue;}
            if(pending_glob[op * WS_NK_ALL + k] != 0) {continue;}
            uint64_t pgen = 0, pcm = 0, ptok = 0;
            (void)ml_schema_dag::get_slot_published_info(g_wss.op_id[op], sl, pgen, pcm, ptok);
            const bool ret = ws_slot_is_retired(op, k, pgen);
            if(ret && g_wss.audit_retired_gen[op][k] > g_wss.cap_retire_retry_gen[op][k]) {
                ret_exempt = true;
                ret_ops_mask |= (1u << op);
            }
            if(pgen == 0 || (pcm & req_op) != req_op || ret) {
                need_any_cls = true;
            }
        }
        if(!need_any_cls) {continue;}
        const bool init_exempt = (g_wss.cap_open_attempts[k] == 0) && (cap_t_glob[3] < WS_CAP_BOOT_MAX_S);
        /* First open per K is the one-off bootstrap; retirement retries skip only the backoff gap
         * and remain subject to the shared steady-state capture budget. */
        if(!init_exempt) {
            if(!ret_exempt && g_wss.n_full_steps_seen < g_wss.next_cap_full_step[k]) {
                continue;
            }
            const double est_total = cap_t_glob[0] +
                                     (double)(n_active_slots + n_new_admitted + 1) * est_slot_cap_s;
            if(est_total > l0_cap_lim) {
                continue;
            }
        }
        const integertime t1 = t0 + dti_macro;
        const bool ok_out = (All.Ti_nextoutput < 0 || t1 < All.Ti_nextoutput) && (t1 <= TIMEBASE);
        if((t0 % dti_macro) != 0 || !ok_out) {continue;}
        if(!ws_check_physical_step_bounds(t0, t1, dt_disp)) {continue;}
        if(K == 1) {
#ifdef PMGRID
            const bool pm_ok = (pm_synced_t0 && ti_pm_nat == dti_top) || (!pm_synced_t0 && All.PM_Ti_endstep > t1);
            if(!pm_ok) {continue;}
#endif
        } else {
            if(!pm_synced_t0) {continue;}
#ifdef PMGRID
            /* Only open K>=2 capture if native PM steps are >= dti_top and divide dti_macro so PM_Ti_endstep == t1 is achievable. */
            if(ti_pm_nat < dti_top || ti_pm_nat > dti_macro || (dti_macro % ti_pm_nat) != 0) {continue;}
#endif
        }
        /* Consume single initial / per-(op,k)-retirement exemption monotonically upon admission so
         * zero-row, discarded, or oscillating-pending attempts never repeat exemptions. */
        g_wss.cap_open_attempts[k]++;
        for(int op = 0; op < WS_N_OPS_L0; ++op) {
            if((ret_ops_mask & (1u << op)) != 0u) {
                g_wss.cap_retire_retry_gen[op][k] = g_wss.audit_retired_gen[op][k];
            }
        }
        want_open[k] = true;
        any_open = true;
        if(K >= 2) {any_open_kge1 = true;}
        n_new_admitted++;
    }
    if(!any_open) {
        g_wss.wall_capture_s += (MPI_Wtime() - t_start);
        return;
    }
    ws_ensure_global_kinematics();

    const uint64_t loc_quota = std::max<uint64_t>(64ULL, WS_GLOB_CAP / (uint64_t)std::max(1, NTask));
    std::vector<int> cand_idx;
    if(NumPart > 0) {
        int cnt_st[WS_N_STRATA]{};
        const bool use_native_tb = g_wss.ro_deferred_to_native;
        const bool gpu_cap_ok = ws_can_run_gpu_inplace(NumPart) &&
                                (use_native_tb || (g_wss.d_ro_ti_valid && g_wss.d_ro_ti != nullptr));
        if(gpu_cap_ok) {
            Kokkos::View<int*, Kokkos::DefaultExecutionSpace> d_cnt("ws_cap_cnt", WS_N_STRATA);
            Kokkos::deep_copy(d_cnt, 0);
            const particle_data *kp = P;
            const gas_cell_data *kc = CellP;
            const int ngas = N_gas;
            const integertime *d_ti = use_native_tb ? nullptr : g_wss.d_ro_ti;
            Kokkos::parallel_for("ws_cap_pass1_gpu", Kokkos::RangePolicy<int>(0, NumPart),
                KOKKOS_LAMBDA(const int i) {
                    if(ws_particle_excluded_native_only(i, ngas, kp, kc)) {return;}
                    integertime dti_i = dti_top;
                    if(use_native_tb) {
                        const int tb = (int)kp[i].TimeBin;
                        if(tb > 0 && tb < TIMEBINS) {dti_i = GET_INTEGERTIME_FROM_TIMEBIN(tb);}
                    } else if(d_ti[i] > 0) {
                        dti_i = d_ti[i];
                    }
                    const int st = ws_particle_stratum_impl(i, ngas, kp, kc, dti_i, dti_top);
                    Kokkos::atomic_inc(&d_cnt(st));
                });
            auto h_cnt = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_cnt);
            for(int st = 0; st < WS_N_STRATA; ++st) {cnt_st[st] = h_cnt(st);}
            int cls_pop[WS_N_CLASSES] = {0, 0};
            for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
                const int jb_start = any_open_kge1 ? 0 : 1;
                for(int jb = jb_start; jb < WS_N_STRATA_CLASS; ++jb) {
                    if(cnt_st[cls * WS_N_STRATA_CLASS + jb] > 0) {cls_pop[cls]++;}
                }
            }
            const int n_cls_active = (cls_pop[0] > 0 ? 1 : 0) + (cls_pop[1] > 0 ? 1 : 0);
            if(n_cls_active > 0) {
                size_t q_st[WS_N_STRATA]{};
                size_t rem = (size_t)loc_quota;
                for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
                    if(cls_pop[cls] == 0) {continue;}
                    const size_t cls_q = (size_t)loc_quota / (size_t)n_cls_active;
                    const int st0 = cls * WS_N_STRATA_CLASS;
                    size_t cls_rem = cls_q;
                    if(any_open_kge1 && cnt_st[st0] > 0) {
                        const size_t q0 = std::min((size_t)cnt_st[st0],
                                                   (cls_pop[cls] == 1) ? cls_q : ((3 * cls_q) / 4));
                        q_st[st0] = q0;
                        cls_rem -= q0;
                        rem = (rem >= q0) ? (rem - q0) : 0;
                    }
                    int n_sub = 0;
                    for(int jb = 1; jb < WS_N_STRATA_CLASS; ++jb) {
                        if(cnt_st[st0 + jb] > 0) {n_sub++;}
                    }
                    if(n_sub > 0 && cls_rem > 0) {
                        for(int jb = 1; jb < WS_N_STRATA_CLASS; ++jb) {
                            const int st = st0 + jb;
                            if(cnt_st[st] > 0) {
                                const size_t qs = std::min((size_t)cnt_st[st], cls_rem / (size_t)n_sub);
                                q_st[st] = qs;
                                rem = (rem >= qs) ? (rem - qs) : 0;
                            }
                        }
                    }
                }
                for(int st = 0; st < WS_N_STRATA && rem > 0; ++st) {
                    const int jb = st % WS_N_STRATA_CLASS;
                    if(!any_open_kge1 && jb == 0) {continue;}
                    const size_t avail = ((size_t)cnt_st[st] > q_st[st]) ? ((size_t)cnt_st[st] - q_st[st]) : 0;
                    const size_t add = std::min(rem, avail);
                    q_st[st] += add;
                    rem -= add;
                }
                size_t tot_q = 0;
                Kokkos::View<int*, Kokkos::DefaultExecutionSpace> d_q("ws_cap_q", WS_N_STRATA);
                Kokkos::View<int*, Kokkos::DefaultExecutionSpace> d_str("ws_cap_str", WS_N_STRATA);
                Kokkos::View<int*, Kokkos::DefaultExecutionSpace> d_off("ws_cap_off", WS_N_STRATA);
                Kokkos::View<int*, Kokkos::DefaultExecutionSpace> d_seen("ws_cap_seen", WS_N_STRATA);
                Kokkos::View<int*, Kokkos::DefaultExecutionSpace> d_taken("ws_cap_taken", WS_N_STRATA);
                auto h_q   = Kokkos::create_mirror_view(d_q);
                auto h_str = Kokkos::create_mirror_view(d_str);
                auto h_off = Kokkos::create_mirror_view(d_off);
                for(int st = 0; st < WS_N_STRATA; ++st) {
                    h_q(st)   = (int)q_st[st];
                    h_str(st) = (q_st[st] > 0 && (size_t)cnt_st[st] > q_st[st])
                              ? (int)((size_t)cnt_st[st] / q_st[st]) : 1;
                    h_off(st) = (int)tot_q;
                    tot_q += q_st[st];
                }
                if(tot_q > 0) {
                    Kokkos::deep_copy(d_q, h_q);
                    Kokkos::deep_copy(d_str, h_str);
                    Kokkos::deep_copy(d_off, h_off);
                    Kokkos::deep_copy(d_seen, 0);
                    Kokkos::deep_copy(d_taken, 0);
                    Kokkos::View<int*, Kokkos::DefaultExecutionSpace> d_sel("ws_cap_sel", tot_q);
                    Kokkos::deep_copy(d_sel, -1);
                    Kokkos::parallel_for("ws_cap_pass2_gpu", Kokkos::RangePolicy<int>(0, NumPart),
                        KOKKOS_LAMBDA(const int i) {
                            if(ws_particle_excluded_native_only(i, ngas, kp, kc)) {return;}
                            integertime dti_i = dti_top;
                            if(use_native_tb) {
                                const int tb = (int)kp[i].TimeBin;
                                if(tb > 0 && tb < TIMEBINS) {dti_i = GET_INTEGERTIME_FROM_TIMEBIN(tb);}
                            } else if(d_ti[i] > 0) {
                                dti_i = d_ti[i];
                            }
                            const int st = ws_particle_stratum_impl(i, ngas, kp, kc, dti_i, dti_top);
                            const int q = d_q(st);
                            if(q <= 0) {return;}
                            const int sidx = Kokkos::atomic_fetch_add(&d_seen(st), 1);
                            if((sidx % d_str(st)) != 0) {return;}
                            const int slot_pos = Kokkos::atomic_fetch_add(&d_taken(st), 1);
                            if(slot_pos < q) {
                                d_sel(d_off(st) + slot_pos) = i;
                            }
                        });
                    auto h_sel = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_sel);
                    cand_idx.reserve(tot_q);
                    for(size_t m = 0; m < tot_q; ++m) {
                        if(h_sel(m) >= 0) {cand_idx.push_back(h_sel(m));}
                    }
                    std::sort(cand_idx.begin(), cand_idx.end());
                }
            }
        } else {
            for(int i = 0; i < NumPart; ++i) {
                if(ws_particle_excluded_native_only(i, N_gas, P, CellP)) {continue;}
                cnt_st[ws_particle_stratum(i, dti_top)]++;
            }
            int cls_pop[WS_N_CLASSES] = {0, 0};
            for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
                const int jb_start = any_open_kge1 ? 0 : 1;
                for(int jb = jb_start; jb < WS_N_STRATA_CLASS; ++jb) {
                    if(cnt_st[cls * WS_N_STRATA_CLASS + jb] > 0) {cls_pop[cls]++;}
                }
            }
            const int n_cls_active = (cls_pop[0] > 0 ? 1 : 0) + (cls_pop[1] > 0 ? 1 : 0);
            if(n_cls_active > 0) {
                size_t q_st[WS_N_STRATA]{};
                size_t rem = (size_t)loc_quota;
                for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
                    if(cls_pop[cls] == 0) {continue;}
                    const size_t cls_q = (size_t)loc_quota / (size_t)n_cls_active;
                    const int st0 = cls * WS_N_STRATA_CLASS;
                    size_t cls_rem = cls_q;
                    if(any_open_kge1 && cnt_st[st0] > 0) {
                        const size_t q0 = std::min((size_t)cnt_st[st0],
                                                   (cls_pop[cls] == 1) ? cls_q : ((3 * cls_q) / 4));
                        q_st[st0] = q0;
                        cls_rem -= q0;
                        rem = (rem >= q0) ? (rem - q0) : 0;
                    }
                    int n_sub = 0;
                    for(int jb = 1; jb < WS_N_STRATA_CLASS; ++jb) {
                        if(cnt_st[st0 + jb] > 0) {n_sub++;}
                    }
                    if(n_sub > 0 && cls_rem > 0) {
                        for(int jb = 1; jb < WS_N_STRATA_CLASS; ++jb) {
                            const int st = st0 + jb;
                            if(cnt_st[st] > 0) {
                                const size_t qs = std::min((size_t)cnt_st[st], cls_rem / (size_t)n_sub);
                                q_st[st] = qs;
                                rem = (rem >= qs) ? (rem - qs) : 0;
                            }
                        }
                    }
                }
                for(int st = 0; st < WS_N_STRATA && rem > 0; ++st) {
                    const int jb = st % WS_N_STRATA_CLASS;
                    if(!any_open_kge1 && jb == 0) {continue;}
                    const size_t avail = ((size_t)cnt_st[st] > q_st[st]) ? ((size_t)cnt_st[st] - q_st[st]) : 0;
                    const size_t add = std::min(rem, avail);
                    q_st[st] += add;
                    rem -= add;
                }
                int stride_st[WS_N_STRATA]{};
                int seen_st[WS_N_STRATA]{};
                size_t taken_st[WS_N_STRATA]{};
                for(int st = 0; st < WS_N_STRATA; ++st) {
                    stride_st[st] = (q_st[st] > 0 && (size_t)cnt_st[st] > q_st[st])
                                  ? (int)((size_t)cnt_st[st] / q_st[st]) : 1;
                }
                cand_idx.reserve((size_t)loc_quota);
                for(int i = 0; i < NumPart; ++i) {
                    if(ws_particle_excluded_native_only(i, N_gas, P, CellP)) {continue;}
                    const int st = ws_particle_stratum(i, dti_top);
                    const int sidx = seen_st[st]++;
                    if(taken_st[st] < q_st[st] && (sidx % stride_st[st]) == 0) {
                        cand_idx.push_back(i);
                        taken_st[st]++;
                    }
                }
            }
        }
    }

    std::vector<WsCaptureKey> loc_keys;
    loc_keys.reserve(cand_idx.size());
    for(size_t s = 0; s < cand_idx.size(); ++s) {
        const int i = cand_idx[s];
        loc_keys.push_back({(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number,
                            (uint64_t)P[i].ID_generation, (int32_t)P[i].Type,
                            (int32_t)ThisTask, (int32_t)s, 0});
    }
    const int n_loc_b = (int)(loc_keys.size() * sizeof(WsCaptureKey));
    std::vector<int> rcnt(NTask, 0), rdisp(NTask, 0);
    MPI_Allgather(&n_loc_b, 1, MPI_INT, rcnt.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int tot_b = 0;
    for(int r = 0; r < NTask; ++r) {rdisp[r] = tot_b; tot_b += rcnt[r];}
    if(tot_b <= 0) {
        for(int k = 0; k < WS_NK_ALL; ++k) {
            if(want_open[k]) {
                g_wss.cap_backoff_gap[k] = std::min(64, std::max(1, g_wss.cap_backoff_gap[k] * 2));
                g_wss.next_cap_full_step[k] = g_wss.n_full_steps_seen + (long long)g_wss.cap_backoff_gap[k];
            }
        }
        g_wss.wall_capture_s += (MPI_Wtime() - t_start);
        return;
    }
    std::vector<WsCaptureKey> all_keys((size_t)tot_b / sizeof(WsCaptureKey));
    MPI_Allgatherv(loc_keys.empty() ? nullptr : loc_keys.data(), n_loc_b, MPI_BYTE,
                   all_keys.data(), rcnt.data(), rdisp.data(), MPI_BYTE, MPI_COMM_WORLD);

    std::vector<WsIdentKey> sorted_ids;
    sorted_ids.reserve(all_keys.size());
    for(const auto &wk : all_keys) {sorted_ids.push_back({wk.id, wk.child, wk.gen, wk.type, 0});}
    std::sort(sorted_ids.begin(), sorted_ids.end(), ws_ident_less);
    sorted_ids.erase(std::unique(sorted_ids.begin(), sorted_ids.end(), ws_ident_eq), sorted_ids.end());

    std::vector<int> gcnt_t0;
    ws_count_identities_global(sorted_ids, gcnt_t0);

    /* Filter local candidates to identity-unique (global count == 1 at t_0) */
    std::vector<int> uniq_cand;
    uniq_cand.reserve(cand_idx.size());
    for(size_t s = 0; s < cand_idx.size(); ++s) {
        const WsCaptureKey &wk = loc_keys[s];
        const WsIdentKey q{wk.id, wk.child, wk.gen, wk.type, 0};
        auto it = std::lower_bound(sorted_ids.begin(), sorted_ids.end(), q, ws_ident_less);
        if(it != sorted_ids.end() && ws_ident_eq(*it, q) && gcnt_t0[(size_t)(it - sorted_ids.begin())] == 1) {
            uniq_cand.push_back(cand_idx[s]);
        }
    }

    for(int k = 0; k < WS_NK_ALL; ++k) {
        if(!want_open[k]) {continue;}
        WsWindowSlot &slot = g_wss.cap_slots[k];
        const int K = WS_K_LIST[k];
        const integertime dti_macro = (integertime)K * dti_top;
#ifdef SUPER_TIMESTEP_DIFFUSION
        if(!g_wss.sts_boundary_at_t0) {continue;}
        const bool sts_block_gas = (All.TotN_gas > 0 && dti_macro > g_wss.sts_min_gas_ro_ti_at_t0);
        if(K >= 2 && sts_block_gas) {continue;}
#else
        const bool sts_block_gas = false;
#endif
        const integertime t1 = t0 + dti_macro;
        const integertime pm_step_open = ws_window_pm_step(K, pm_synced_t0, ti_pm_nat, dti_top);
        const bool pm_open = (pm_step_open > 0);

        slot.rows.clear();
        slot.rows.reserve(uniq_cand.size());
        const WsKinScales ks_cap0 = ws_pack_kin_scales();
        for(int i : uniq_cand) {
            const int st_i = ws_particle_stratum(i, dti_top);
            if(K == 1 && (st_i % WS_N_STRATA_CLASS) == 0) {continue;}
            if(sts_block_gas && st_i >= WS_N_STRATA_CLASS) {continue;}
            WsCapturedT0 rec{};
            rec.key = {(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number,
                       (uint64_t)P[i].ID_generation, (int32_t)P[i].Type,
                       (int32_t)ThisTask, (int32_t)slot.rows.size(), 0};
            rec.stratum  = st_i;
            rec.has_cell = (rec.stratum >= (WS_N_STRATA / 2)) ? 1 : 0;
            integertime dti_i = dti_top;
            if(g_wss.ro_deferred_to_native) {
                const int tb = (int)P[i].TimeBin;
                if(tb > 0 && tb < TIMEBINS) {dti_i = GET_INTEGERTIME_FROM_TIMEBIN(tb);}
            } else if((size_t)i < g_wss.h_ro_ti.size() && g_wss.h_ro_ti[(size_t)i] > 0) {
                dti_i = g_wss.h_ro_ti[(size_t)i];
            }
            if(!ws_extract_features(i, P, CellP, dti_macro, dti_i,
                                    ks_cap0,
                                    rec.x_in, rec.basis)) {
                continue;
            }
            for(int d = 0; d < 3; ++d) {
                rec.x_base[d] = (double)P[i].Pos[d];
                rec.v_base[d] = (double)P[i].Vel[d];
            }
            rec.u_base = rec.has_cell ? (double)CellP[i].InternalEnergy : 1.0;
#ifdef MAGNETIC
            for(int d = 0; d < 3; ++d) {rec.B_base[d] = rec.has_cell ? (double)CellP[i].B[d] : 0.0;}
#endif
            slot.rows.push_back(rec);
        }

        std::vector<WsCaptureKey> final_loc_keys;
        final_loc_keys.reserve(slot.rows.size());
        for(const auto &r : slot.rows) {final_loc_keys.push_back(r.key);}
        const int fn_b = (int)(final_loc_keys.size() * sizeof(WsCaptureKey));
        MPI_Allgather(&fn_b, 1, MPI_INT, rcnt.data(), 1, MPI_INT, MPI_COMM_WORLD);
        tot_b = 0;
        for(int r = 0; r < NTask; ++r) {rdisp[r] = tot_b; tot_b += rcnt[r];}
        if(tot_b <= 0) {
            g_wss.cap_backoff_gap[k] = std::min(64, std::max(1, g_wss.cap_backoff_gap[k] * 2));
            g_wss.next_cap_full_step[k] = g_wss.n_full_steps_seen + (long long)g_wss.cap_backoff_gap[k];
            slot.rows.clear();
            slot.global_keys.clear();
            continue;
        }
        slot.global_keys.resize((size_t)tot_b / sizeof(WsCaptureKey));
        MPI_Allgatherv(final_loc_keys.empty() ? nullptr : final_loc_keys.data(), fn_b, MPI_BYTE,
                       slot.global_keys.data(), rcnt.data(), rdisp.data(), MPI_BYTE, MPI_COMM_WORLD);

        slot.active            = true;
        slot.k_idx             = k;
        slot.K                 = K;
        slot.t0                = t0;
        slot.t1                = t1;
        slot.dti_top           = dti_top;
        slot.ti_pm_nat         = ti_pm_nat;
        slot.pm_step_t0        = pm_step_open;
        slot.req_strata_t0     = req_strata_glob;
        slot.top_bin           = g_wss.ro_top_bin;
        slot.pm_expected_at_t1 = pm_open ? 1 : 0;
        slot.tot_numpart_t0    = All.TotNumPart;
        slot.tot_ngas_t0       = All.TotN_gas;
        slot.open_deploy_epoch = g_wss.deploy_audit_epoch;
    }
    ws_sync_coexistence_overrides();
    const double dt_open = MPI_Wtime() - t_start;
    g_wss.wall_capture_s += dt_open;
    if(!g_wss.l0_boot_cap_recorded) {
        g_wss.wall_cap_boot_s += dt_open;
        g_wss.l0_boot_cap_recorded = true;
    }
}

static void ws_harvest_due_capture_slots(void)
{
    const double t_start = MPI_Wtime();
    const integertime now = All.Ti_Current;
    bool any_valid_harvest = false;
    for(int k = 0; k < WS_NK_ALL; ++k) {
        WsWindowSlot &slot = g_wss.cap_slots[k];
        if(!slot.active) {continue;}
        if(now < slot.t1) {continue;}
        g_wss.n_cap_harvests_done++;

        /* Native SF / merge / split are filtered per-particle by global identity uniqueness below;
         * do NOT discard the entire capture window on unrelated discrete events elsewhere in the box. */
        bool valid_win = (now == slot.t1 && Flag_FullStep == 1 &&
                          slot.open_deploy_epoch == g_wss.deploy_audit_epoch);
#ifdef PMGRID
        if(slot.pm_expected_at_t1 && All.PM_Ti_endstep != slot.t1) {valid_win = false;}
#endif
        int valid_glob = 0;
        int valid_loc = valid_win ? 1 : 0;
        MPI_Allreduce(&valid_loc, &valid_glob, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!valid_glob) {
            g_wss.cap_backoff_gap[k] = std::min(64, std::max(1, g_wss.cap_backoff_gap[k] * 2));
            g_wss.next_cap_full_step[k] = g_wss.n_full_steps_seen + (long long)g_wss.cap_backoff_gap[k];
            slot.active = false;
            slot.rows.clear();
            slot.global_keys.clear();
            continue;
        }
        any_valid_harvest = true;

        std::vector<WsIdentKey> sorted_ids;
        sorted_ids.reserve(slot.global_keys.size());
        for(const auto &wk : slot.global_keys) {sorted_ids.push_back({wk.id, wk.child, wk.gen, wk.type, 0});}
        std::sort(sorted_ids.begin(), sorted_ids.end(), ws_ident_less);
        sorted_ids.erase(std::unique(sorted_ids.begin(), sorted_ids.end(), ws_ident_eq), sorted_ids.end());
        std::vector<int> gcnt_t1;
        ws_count_identities_global(sorted_ids, gcnt_t1);

        std::vector<int> id_to_gk(sorted_ids.size(), -1);
        for(size_t gk = 0; gk < slot.global_keys.size(); ++gk) {
            const WsIdentKey q{slot.global_keys[gk].id, slot.global_keys[gk].child,
                               slot.global_keys[gk].gen, slot.global_keys[gk].type, 0};
            auto it = std::lower_bound(sorted_ids.begin(), sorted_ids.end(), q, ws_ident_less);
            if(it != sorted_ids.end() && ws_ident_eq(*it, q)) {
                id_to_gk[(size_t)(it - sorted_ids.begin())] = (int)gk;
            }
        }

        std::vector<std::vector<WsEndpointRow>> send_buckets((size_t)NTask);
        if(!sorted_ids.empty() && NumPart > 0) {
            WsIdentBloom bloom{};
            for(const auto &sk : sorted_ids) {bloom.insert(sk);}
            struct WsMatchHit { int p_idx; int origin_rank; int origin_slot; };
            std::vector<WsMatchHit> hits;
#ifdef _OPENMP
#pragma omp parallel
            {
                std::vector<WsMatchHit> loc_hits;
#pragma omp for schedule(static) nowait
                for(int i = 0; i < NumPart; ++i) {
                    if(P[i].Mass <= 0.0) {continue;}
                    const WsIdentKey q{(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number,
                                       (uint64_t)P[i].ID_generation, (int32_t)P[i].Type, 0};
                    if(!bloom.maybe_contains(q)) {continue;}
                    auto it = std::lower_bound(sorted_ids.begin(), sorted_ids.end(), q, ws_ident_less);
                    if(it == sorted_ids.end() || !ws_ident_eq(*it, q)) {continue;}
                    const size_t sid = (size_t)(it - sorted_ids.begin());
                    if(gcnt_t1[sid] != 1) {continue;}
                    const int gki = id_to_gk[sid];
                    if(gki < 0) {continue;}
                    const WsCaptureKey &wk = slot.global_keys[(size_t)gki];
                    if(wk.origin_rank < 0 || wk.origin_rank >= NTask) {continue;}
                    loc_hits.push_back({i, wk.origin_rank, wk.origin_slot});
                }
#pragma omp critical
                {
                    hits.insert(hits.end(), loc_hits.begin(), loc_hits.end());
                }
            }
#else
            for(int i = 0; i < NumPart; ++i) {
                if(P[i].Mass <= 0.0) {continue;}
                const WsIdentKey q{(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number,
                                   (uint64_t)P[i].ID_generation, (int32_t)P[i].Type, 0};
                if(!bloom.maybe_contains(q)) {continue;}
                auto it = std::lower_bound(sorted_ids.begin(), sorted_ids.end(), q, ws_ident_less);
                if(it == sorted_ids.end() || !ws_ident_eq(*it, q)) {continue;}
                const size_t sid = (size_t)(it - sorted_ids.begin());
                if(gcnt_t1[sid] != 1) {continue;}
                const int gki = id_to_gk[sid];
                if(gki < 0) {continue;}
                const WsCaptureKey &wk = slot.global_keys[(size_t)gki];
                if(wk.origin_rank < 0 || wk.origin_rank >= NTask) {continue;}
                hits.push_back({i, wk.origin_rank, wk.origin_slot});
            }
#endif
            /* Sort hits deterministically by local particle index after parallel merge. */
            std::sort(hits.begin(), hits.end(),
                      [](const WsMatchHit &a, const WsMatchHit &b) {return a.p_idx < b.p_idx;});
            for(const auto &h : hits) {
                WsEndpointRow er{};
                er.origin_slot = h.origin_slot;
                er.has_cell    = (P[h.p_idx].Type == 0 && CellP != nullptr && h.p_idx < N_gas) ? 1 : 0;
                er.p_end       = P[h.p_idx];
                if(er.has_cell) {er.c_end = CellP[h.p_idx];}
                send_buckets[(size_t)h.origin_rank].push_back(er);
            }
        }

        std::vector<int> scnt(NTask, 0), rcnt(NTask, 0), sdisp(NTask, 0), rdisp(NTask, 0);
        int tot_s = 0;
        for(int r = 0; r < NTask; ++r) {
            scnt[r] = (int)(send_buckets[(size_t)r].size() * sizeof(WsEndpointRow));
            sdisp[r] = tot_s;
            tot_s += scnt[r];
        }
        MPI_Alltoall(scnt.data(), 1, MPI_INT, rcnt.data(), 1, MPI_INT, MPI_COMM_WORLD);
        int tot_r = 0;
        for(int r = 0; r < NTask; ++r) {rdisp[r] = tot_r; tot_r += rcnt[r];}

        /* Live collective RAM check on actual skewed send/recv bytes before allocating overlapping buffers. */
        const double harv_bytes_loc = (double)tot_s + (double)tot_r;
        double harv_node_sum = 0.0;
        MPI_Allreduce(&harv_bytes_loc, &harv_node_sum, 1, MPI_DOUBLE, MPI_SUM, g_wss.node_comm);
        double harv_mem_avail = 0.0;
        if(g_wss.node_rank == 0) {harv_mem_avail = ws_read_mem_available_bytes();}
        MPI_Bcast(&harv_mem_avail, 1, MPI_DOUBLE, 0, g_wss.node_comm);
        int harv_fit_loc = (harv_mem_avail > 0.0 && harv_node_sum <= 0.50 * harv_mem_avail) ? 1 : 0;
        int harv_fit_all = 0;
        MPI_Allreduce(&harv_fit_loc, &harv_fit_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!harv_fit_all) {
            g_wss.cap_backoff_gap[k] = std::min(64, std::max(1, g_wss.cap_backoff_gap[k] * 2));
            g_wss.next_cap_full_step[k] = g_wss.n_full_steps_seen + (long long)g_wss.cap_backoff_gap[k];
            slot.active = false;
            slot.rows.clear();
            slot.global_keys.clear();
            continue;
        }

        std::vector<WsEndpointRow> send_flat((size_t)tot_s / sizeof(WsEndpointRow));
        size_t pos = 0;
        for(int r = 0; r < NTask; ++r) {
            for(const auto &er : send_buckets[(size_t)r]) {send_flat[pos++] = er;}
        }
        /* Free send_buckets BEFORE allocating recv_flat to minimize peak harvest memory */
        std::vector<std::vector<WsEndpointRow>>().swap(send_buckets);
        std::vector<WsEndpointRow> recv_flat((size_t)tot_r / sizeof(WsEndpointRow));
        MPI_Alltoallv(send_flat.empty() ? nullptr : send_flat.data(), scnt.data(), sdisp.data(), MPI_BYTE,
                      recv_flat.empty() ? nullptr : recv_flat.data(), rcnt.data(), rdisp.data(), MPI_BYTE,
                      MPI_COMM_WORLD);
        std::vector<WsEndpointRow>().swap(send_flat);

        const size_t n_recv = recv_flat.size();
        std::vector<uint8_t> row_ok(n_recv, 0);
        std::vector<double>  row_y(n_recv * WS_OUT_DIM, 0.0);
        std::vector<int>     row_st(n_recv, 0);
        integertime ti_pm_close = 0;
#ifdef PMGRID
        if(slot.pm_step_t0 > 0 && All.PM_Ti_endstep == slot.t1 && All.PM_Ti_endstep > All.PM_Ti_begstep) {
            ti_pm_close = All.PM_Ti_endstep - All.PM_Ti_begstep;
        }
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for(size_t idx = 0; idx < n_recv; ++idx) {
            const WsEndpointRow &er = recv_flat[idx];
            if(er.origin_slot < 0 || (size_t)er.origin_slot >= slot.rows.size()) {continue;}
            const WsCapturedT0 &t0r = slot.rows[(size_t)er.origin_slot];
            const int st = std::max(0, std::min(WS_N_STRATA - 1, (int)t0r.stratum));
            row_st[idx] = st;
            if(ws_solve_forward_preimage(t0r, er, slot.t0, slot.t1, ti_pm_close,
                                         &row_y[idx * WS_OUT_DIM])) {
                row_ok[idx] = 1;
            }
        }

        /* Match ml_schema::ShapeView::sample_stride = input + value_targets + 1 (trailing weight),
         * split cleanly across dedicated top-bin (jb==0) and sub-bin (jb>=1) operators for each
         * physics class so extreme multi-orbit core residuals never poison top-bin y_std/gradients. */
        const int dout_cls[WS_N_CLASSES] = {WS_OUT_DIM_CL, WS_OUT_DIM_GAS};
        std::vector<double> vals_op[WS_N_OPS_L0];
        std::vector<ml_schema_dag::SampleRowMeta> metas_op[WS_N_OPS_L0];
        double diag_loc[WS_N_STRATA * 4]{}; /* per-stratum: [n_ok, sum_dx2, sum_dv2, sum_dxi2] */
        for(size_t idx = 0; idx < n_recv; ++idx) {
            const WsEndpointRow &er = recv_flat[idx];
            if(er.origin_slot < 0 || (size_t)er.origin_slot >= slot.rows.size()) {continue;}
            const int st = row_st[idx];
            if(!row_ok[idx]) {
                g_wss.preimage_discard_stratum[k][st]++;
                continue;
            }
            g_wss.preimage_ok_stratum[k][st]++;
            const int cls = (st >= WS_N_STRATA_CLASS) ? 1 : 0;
            const int op  = ws_op_for_stratum(st);
            const int st_loc = ws_local_stratum(st);
            const int d_out = dout_cls[cls];
            const WsCapturedT0 &t0r = slot.rows[(size_t)er.origin_slot];
            const double *yp = &row_y[idx * WS_OUT_DIM];
            if(!g_wss.tgt_diag_printed[k]) {
                double dx2 = 0.0, dv2 = 0.0;
                for(int m = 0; m < WS_NVEC; ++m) {
                    dx2 += yp[m] * yp[m];
                    dv2 += yp[WS_NVEC + m] * yp[WS_NVEC + m];
                }
                const double dxi2 = (cls == 1) ? (yp[2 * WS_NVEC] * yp[2 * WS_NVEC]) : 0.0;
                diag_loc[st * 4 + 0] += 1.0;
                diag_loc[st * 4 + 1] += dx2 / (double)WS_NVEC;
                diag_loc[st * 4 + 2] += dv2 / (double)WS_NVEC;
                diag_loc[st * 4 + 3] += dxi2;
            }
            if(ws_op_slot_for_k(op, k) < 0) {continue;}
            for(int d = 0; d < WS_IN_DIM; ++d) {vals_op[op].push_back(t0r.x_in[d]);}
            for(int c = 0; c < d_out;     ++c) {vals_op[op].push_back(ws_asinh_encode(yp[c]));}
            vals_op[op].push_back(1.0); /* trailing sample weight matching sample_stride */
            ml_schema_dag::SampleRowMeta m{};
            const uint64_t seq = g_wss.obs_seq++;
            m.observation = {1ULL, (uint64_t)ThisTask, seq};
            m.group       = {1ULL, 1ULL, 0ULL, (uint64_t)t0r.key.id ^ ((uint64_t)t0r.key.child * 0x9e3779b97f4a7c15ULL)};
            m.route       = (uint64_t)st_loc;
            m.ti_begin    = (uint64_t)slot.t0;
            m.dti         = std::max<uint64_t>(1ULL, (uint64_t)(slot.t1 - slot.t0));
            m.weight      = 1.0;
            m.flags       = ml_freeze::Eligible;
            metas_op[op].push_back(m);
        }

        if(!g_wss.tgt_diag_printed[k]) {
            g_wss.tgt_diag_printed[k] = true;
            double diag_glob[WS_N_STRATA * 4]{};
            MPI_Allreduce(diag_loc, diag_glob, WS_N_STRATA * 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            if(ThisTask == 0) {
                printf("[ML_WS_STEP] first_harvest_tgt_rms K=%d:", WS_K_LIST[k]);
                for(int st = 0; st < WS_N_STRATA; ++st) {
                    const double n_st = diag_glob[st * 4 + 0];
                    if(n_st < 1.0) {continue;}
                    const double rdx = sqrt(diag_glob[st * 4 + 1] / n_st);
                    const double rdv = sqrt(diag_glob[st * 4 + 2] / n_st);
                    const double rxi = sqrt(diag_glob[st * 4 + 3] / n_st);
                    printf(" st%d(n=%.0f,dx=%.3g,dv=%.3g%s%.3g)", st, n_st, rdx, rdv,
                           (st >= WS_N_STRATA_CLASS) ? ",xi=" : ",z=", rxi);
                }
                printf("\n");
                fflush(stdout);
            }
        }

        long long n_sub_loc[WS_N_OPS_L0]{}, n_sub_glob[WS_N_OPS_L0]{};
        for(int op = 0; op < WS_N_OPS_L0; ++op) {n_sub_loc[op] = (long long)metas_op[op].size();}
        MPI_Allreduce(n_sub_loc, n_sub_glob, WS_N_OPS_L0, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        long long n_sub_tot = 0;
        for(int op = 0; op < WS_N_OPS_L0; ++op) {n_sub_tot += n_sub_glob[op];}
        if(n_sub_tot > 0 && g_ml_whole_state_mode_param == 2) {
            long long dc = 0, rr = 0;
            ghost_exchange_topology_stamp(&dc, &rr);
            const uint64_t topo = ml_engine_pack_topology_epoch(dc, rr);
            g_wss.captured_windows[k]++;
            bool any_still_needs = false;
            bool top_cert_cls[WS_N_CLASSES]{};
            for(int op = 0; op < WS_N_OPS_L0; ++op) {
                const int sl = ws_op_slot_for_k(op, k);
                if(g_wss.op_id[op] < 0 || sl < 0) {continue;}
                if(n_sub_loc[op] > 0) {
                    (void)ml_schema_dag::submit_samples(g_wss.op_id[op], sl, vals_op[op].data(), false,
                                                        metas_op[op].data(), (uint64_t)n_sub_loc[op],
                                                        (uint64_t)NumPart, topo, nullptr);
                }
                g_wss.captured_rows_submitted[op][k] += n_sub_glob[op];
                const int cls = op % WS_N_CLASSES;
                const uint64_t req_c = ws_class_req_mask(slot.req_strata_t0, cls);
                const bool is_top = (op < WS_N_CLASSES);
                const uint64_t req_op = is_top ? (req_c & 1ULL) : ((req_c >> 1) & 0x7FULL);
                uint64_t pgen = 0, pcm = 0, ptok = 0;
                (void)ml_schema_dag::get_slot_published_info(g_wss.op_id[op], sl, pgen, pcm, ptok);
                const bool need_train = (req_op != 0ULL) &&
                                        ((pgen == 0) || ((pcm & req_op) != req_op) || ws_slot_is_retired(op, k, pgen));
                if(is_top) {
                    top_cert_cls[cls] = (!need_train);
                    if(need_train) {any_still_needs = true;}
                } else if(WS_K_LIST[k] == 1 && need_train) {
                    any_still_needs = true;
                }
                /* For K>=2, gate op_sub freeze attempts until op_top for this class and K is certified
                 * so chaotic sub-bins never steal idle GPU steps from primary top-bin certification.
                 * For K=1, op_sub IS the primary operator and triggers immediately. */
                const bool allow_freeze = is_top || (WS_K_LIST[k] == 1) || top_cert_cls[cls];
                const long long cls_pop = (cls == 1)
                                        ? (long long)All.TotN_gas
                                        : std::max(0LL, (long long)All.TotNumPart - (long long)All.TotN_gas);
                const long long base_min = is_top ? 2048LL : 512LL;
                const long long min_rows = (cls_pop > 0LL)
                                         ? std::max(64LL, std::min(base_min, cls_pop / 2LL))
                                         : base_min;
                const int n_steps_train  = is_top ? 1024 : 512;
                if(allow_freeze && need_train &&
                   (g_wss.captured_rows_submitted[op][k] - g_wss.last_freeze_rows[op][k]) >= min_rows &&
                   !ml_schema_dag::slot_has_pending_work(g_wss.op_id[op], sl)) {
                    if(ml_schema_dag::trigger_freeze_attempt(g_wss.op_id[op], sl, n_steps_train, topo, false, 0ULL)) {
                        g_wss.last_freeze_rows[op][k] = g_wss.captured_rows_submitted[op][k];
                    }
                }
            }
            if(any_still_needs) {
                g_wss.cap_backoff_gap[k] = std::min(64, std::max(1, g_wss.cap_backoff_gap[k] * 2));
                g_wss.next_cap_full_step[k] = g_wss.n_full_steps_seen + (long long)g_wss.cap_backoff_gap[k];
            } else {
                g_wss.cap_backoff_gap[k] = 0;
                g_wss.next_cap_full_step[k] = 0;
            }
        } else if(g_ml_whole_state_mode_param == 2) {
            g_wss.cap_backoff_gap[k] = std::min(64, std::max(1, g_wss.cap_backoff_gap[k] * 2));
            g_wss.next_cap_full_step[k] = g_wss.n_full_steps_seen + (long long)g_wss.cap_backoff_gap[k];
        }
        slot.active = false;
        slot.rows.clear();
        slot.global_keys.clear();
    }
    ws_sync_coexistence_overrides();
    const double dt_harv = MPI_Wtime() - t_start;
    g_wss.wall_capture_s += dt_harv;
    if(any_valid_harvest && !g_wss.l0_boot_harvest_recorded) {
        g_wss.wall_cap_boot_s += dt_harv;
        g_wss.l0_boot_harvest_recorded = true;
    }
}

static bool ws_stratum_discard_gate_ok(int k_idx, uint64_t active_cl_mask, uint64_t active_gas_mask)
{
    long long ok_glob[WS_N_STRATA]{}, dis_glob[WS_N_STRATA]{};
    MPI_Allreduce(g_wss.preimage_ok_stratum[k_idx], ok_glob, WS_N_STRATA, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(g_wss.preimage_discard_stratum[k_idx], dis_glob, WS_N_STRATA, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    for(int st = 0; st < WS_N_STRATA; ++st) {
        const int cls = (st >= WS_N_STRATA_CLASS) ? 1 : 0;
        const int jb  = st - cls * WS_N_STRATA_CLASS;
        const uint64_t cm = (cls == 0) ? active_cl_mask : active_gas_mask;
        if((cm & (1ULL << jb)) == 0ULL) {continue;}
        const long long tot = ok_glob[st] + dis_glob[st];
        if(tot >= 16 && (double)dis_glob[st] > 0.05 * (double)tot) {return false;}
    }
    return true;
}

/* ============================================================================
 * Wave 2.2: Level-1 (Sub-Hierarchy) Macro-Window Engine (S in {2, 4, 8})
 * ============================================================================ */

static inline bool ws_check_topo_collective(long long dc_t0, long long rr_t0, bool loc_extra_ok = true)
{
    /* dc tracks g_supply_identity_epoch (domain_Decomposition / rearrange_particle_sequence — real slot moves).
     * rr tracks g_gas_eligibility_epoch (in-place Mass=0 sink swallows / excisions — ZERO slot moves!).
     * Never roll back a macro window when a sink swallows a gas cell in place; all WS loops guard P[i].Mass > 0. */
    long long dc = 0, rr = 0;
    ghost_exchange_topology_stamp(&dc, &rr);
    (void)rr_t0;
    (void)rr;
    int ok_loc = (loc_extra_ok && dc == dc_t0) ? 1 : 0;
    int ok_all = 0;
    MPI_Allreduce(&ok_loc, &ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    return (ok_all != 0);
}

/* Strict-interior wake-up retirement for L0 (NEVER called at macro_t1!). */
static bool ws_retire_woken_l0_interior(void)
{
    if(!g_wss.macro_active || All.Ti_Current <= g_wss.macro_t0 || All.Ti_Current >= g_wss.macro_t1) {
        return true;
    }
    const bool loc_sz_ok = ((int)g_wss.promoted_mask.size() == NumPart);
    if(!ws_check_topo_collective(g_wss.topo_decomps_t0, g_wss.topo_rearranges_t0, loc_sz_ok)) {
        g_wss.macro_abort_pending = true; /* rank-uniform via MPI_LAND */
        return false;
    }
    const int n_act = (int)ActiveParticleList.size();
    for(int a = 0; a < n_act; ++a) {
        const int i = ActiveParticleList[(size_t)a];
        if(i >= 0 && i < NumPart && g_wss.promoted_mask[(size_t)i] == WS_OWN_ACTIVE) {
            g_wss.promoted_mask[(size_t)i] = WS_OWN_RETIRED;
        }
    }
    return true;
}

/* Strict-interior wake-up retirement for L1 (NEVER called at l1_t1!). */
static bool ws_retire_woken_l1_interior(void)
{
    if(!g_wss.l1_active || All.Ti_Current <= g_wss.l1_t0 || All.Ti_Current >= g_wss.l1_t1) {
        return true;
    }
    if(!ws_check_topo_collective(g_wss.l1_topo_decomps_t0, g_wss.l1_topo_rearranges_t0, true)) {
        g_wss.l1_abort_pending = true; /* rank-uniform via MPI_LAND */
        return false;
    }
    const size_t n_l1 = g_wss.l1_active_idx.size();
    for(size_t a = 0; a < n_l1; ++a) {
        if(g_wss.l1_own_state[a] != WS_OWN_ACTIVE) {continue;}
        const int i = g_wss.l1_active_idx[a];
        if(i < 0 || i >= NumPart || P[i].Mass <= 0.0 || P[i].TimeBin != g_wss.l1_bin || P[i].Ti_begstep != g_wss.l1_t0) {
            g_wss.l1_own_state[a] = WS_OWN_RETIRED;
        }
    }
    return true;
}

static inline bool ws_symp_close_eligible(const particle_data &p)
{
    if(p.Mass <= 0.0 || p.Type == 0) {return false;}
#if defined(CBE_INTEGRATOR_RAD_OWN_MESH)
    if(CBE_INTEGRATOR_RAD_DOES_TYPE(p.Type)) {return false;}
#endif
#ifdef KETJU_REGULARIZATION
    if(p.KetjuIntegrated != 0) {return false;}
#endif
    return true;
}

static void ws_l1_release_context_only(void)
{
    g_wss.l1_active          = false;
    g_wss.l1_is_standalone   = false;
    g_wss.l1_all_promoted    = false;
    g_wss.l1_exp_state_ready = false;
    g_wss.l1_abort_pending     = false;
    g_wss.l1_local_mut_abort   = false;
    g_wss.l1_reserved_audit_this_window = false;
    g_wss.l1_hermite_epoch   = 0ULL; /* preserves l0_hermite_epoch untouched! */
    g_wss.l1_active_idx.clear();
    g_wss.l1_own_state.clear();
    g_wss.l1_stratum_of.clear();
    g_wss.l1_y_res.clear();
    g_wss.l1_pos_stamp++;
    if(g_wss.l1_pos_stamp == 0u) {std::fill(g_wss.l1_pos_mark.begin(), g_wss.l1_pos_mark.end(), 0u); g_wss.l1_pos_stamp = 1u;}
    g_wss.l1_endpoint_prov.clear();
}

static bool ws_l1_select_pivot_and_ceiling(double dt_disp,
                                           int &out_b_hi,
                                           int &out_b_dom,
                                           integertime &out_ti_next_coarse,
                                           bool &out_pm_synced,
                                           integertime &out_ti_pm_nat,
                                           integertime &out_ti_pm_ceil,
                                           long long &out_n_act_glob,
                                           long long out_glob_bin_cnt[TIMEBINS])
{
    const integertime t0 = All.Ti_Current;
    /* Fuse active bin counts AND global TimeBinCount into ONE single MPI_Allreduce (P2-1). */
    long long loc_cnt[2 * TIMEBINS]{}, glob_cnt[2 * TIMEBINS]{};
    const int n_act = (int)ActiveParticleList.size();
#ifdef _OPENMP
#pragma omp parallel if(n_act > 4096)
    {
        long long tcnt[TIMEBINS]{};
#pragma omp for schedule(static) nowait
        for(int a = 0; a < n_act; ++a) {
            const int i = ActiveParticleList[(size_t)a];
            if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
            if(g_wss.macro_active && (size_t)i < g_wss.promoted_mask.size() &&
               g_wss.promoted_mask[(size_t)i] != WS_OWN_NONE) {continue;}
            const int b = (int)P[i].TimeBin;
            if(b > 0 && b < TIMEBINS) {tcnt[b]++;}
        }
#pragma omp critical
        {
            for(int b = 1; b < TIMEBINS; ++b) {loc_cnt[b] += tcnt[b];}
        }
    }
#else
    for(int a = 0; a < n_act; ++a) {
        const int i = ActiveParticleList[(size_t)a];
        if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
        if(g_wss.macro_active && (size_t)i < g_wss.promoted_mask.size() &&
           g_wss.promoted_mask[(size_t)i] != WS_OWN_NONE) {continue;}
        const int b = (int)P[i].TimeBin;
        if(b > 0 && b < TIMEBINS) {loc_cnt[b]++;}
    }
#endif
    for(int n = 1; n < TIMEBINS; ++n) {loc_cnt[TIMEBINS + n] = (long long)TimeBinCount[n];}
    MPI_Allreduce(loc_cnt, glob_cnt, 2 * TIMEBINS, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

    int b_hi = 0;
    long long tot_act = 0;
    for(int b = 0; b < TIMEBINS; ++b) {
        if(out_glob_bin_cnt) {out_glob_bin_cnt[b] = glob_cnt[b];}
        if(b >= 1 && glob_cnt[b] > 0) {
            b_hi = b;
            tot_act += glob_cnt[b];
        }
    }
    out_n_act_glob = tot_act;
    if(b_hi <= 0 || tot_act <= 0) {return false;}

    /* Work-dominant active bin maximizing N_active(b) * 2^(b_hi - b). */
    int b_dom = b_hi;
    double best_work = -1.0;
    for(int b = 1; b <= b_hi; ++b) {
        if(glob_cnt[b] <= 0) {continue;}
        const int shift = std::min(b_hi - b, 30);
        const double w = (double)glob_cnt[b] * (double)(1ULL << shift);
        if(w > best_work) {
            best_work = w;
            b_dom = b;
        }
    }

    /* Earliest wake-up time of any coarser occupied bin n > b_hi (exact from fused glob_cnt, zero 2nd collective). */
    integertime ti_coarse_glob = TIMEBASE;
    for(int n = b_hi + 1; n < TIMEBINS; ++n) {
        if(glob_cnt[TIMEBINS + n] > 0) {
            const integertime dti_n = GET_INTEGERTIME_FROM_TIMEBIN(n);
            const integertime ti_n  = (t0 / dti_n) * dti_n + dti_n;
            if(ti_n < ti_coarse_glob) {ti_coarse_glob = ti_n;}
        }
    }

    bool pm_synced = false;
    integertime ti_pm_nat = 0;
    integertime ti_pm_ceil = TIMEBASE;
#ifdef PMGRID
    pm_synced = (All.PM_Ti_endstep == t0);
    if(pm_synced) {
        ti_pm_nat = compute_pm_ti_step(dt_disp, All.Timebase_interval,
                                       All.PM_Ti_begstep, All.PM_Ti_endstep,
                                       t0, TimeBinActive, false);
        ti_pm_ceil = (ti_pm_nat > 0 && ti_pm_nat <= TIMEBASE - t0) ? (t0 + ti_pm_nat) : t0;
    } else {
        ti_pm_ceil = (All.PM_Ti_endstep > t0) ? All.PM_Ti_endstep : t0;
    }
#else
    (void)dt_disp;
#endif

    out_b_hi = b_hi;
    out_b_dom = b_dom;
    out_ti_next_coarse = ti_coarse_glob;
    out_pm_synced = pm_synced;
    out_ti_pm_nat = ti_pm_nat;
    out_ti_pm_ceil = ti_pm_ceil;
    return true;
}

/* Pick work-dominant active bin b <= b_hi whose S-multiple jump dti_l1 = S * 2^b fits span_max
 * and is exactly aligned at t0 (t0 % dti_l1 == 0), unlocking L1 on EVERY sub-step level! */
static inline int ws_l1_pick_eligible_bdom(int b_hi, const long long glob_bin_cnt[TIMEBINS],
                                           integertime t0, integertime span_max, int S)
{
    if(span_max <= 0 || S < 2) {return -1;}
    int best_b = -1;
    double best_work = -1.0;
    for(int b = 1; b <= b_hi; ++b) {
        if(glob_bin_cnt[b] <= 0) {continue;}
        const integertime dti_b = GET_INTEGERTIME_FROM_TIMEBIN(b);
        if(dti_b <= 0 || dti_b > span_max / (integertime)S) {continue;}
        const integertime dti_l1 = (integertime)S * dti_b;
        if((t0 % dti_l1) != 0) {continue;}
        const int shift = std::min(b_hi - b, 30);
        const double w = (double)glob_bin_cnt[b] * (double)(1ULL << shift);
        if(w > best_work) {
            best_work = w;
            best_b = b;
        }
    }
    return best_b;
}

static bool ws_l1_run_readonly_bins(double dt_disp, bool charge_to_capture = false)
{
    const double t0 = MPI_Wtime();
    g_wss.l1_ro_valid_this_step = false;
    g_wss.l1_ro_deferred_to_native = false;
    const double dt_turb_drv =
#if defined(TURB_DRIVING) && !defined(TURB_DRIVING_UPDATE_FORCE_ON_TURBUPDATE)
        1.9 * st_return_dt_between_updates();
#else
        0.0;
#endif
    const int n_act = (int)ActiveParticleList.size();
    g_wss.l1_ro_idx.resize((size_t)n_act);
    g_wss.l1_ro_bins.resize((size_t)n_act);
    g_wss.l1_ro_ti.resize((size_t)n_act);
    if(n_act > 0) {
        std::memcpy(g_wss.l1_ro_idx.data(), ActiveParticleList.data(), (size_t)n_act * sizeof(int));
        int max_b_loc = 0;
        gizmo_timestep_readonly_bins_indexed_host(g_wss.l1_ro_idx.data(), n_act,
                                                  dt_disp, dt_turb_drv,
                                                  g_wss.l1_ro_bins.data(), g_wss.l1_ro_ti.data(),
                                                  &max_b_loc);
    }
#if defined(FORCE_EQUAL_TIMESTEPS) || defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
    {
        int max_b_clamp = 0;
        gizmo_timestep_readonly_apply_global_clamps(
            g_wss.l1_ro_idx.empty() ? nullptr : g_wss.l1_ro_idx.data(), n_act,
            dt_disp, dt_turb_drv,
            g_wss.l1_ro_bins.empty() ? nullptr : g_wss.l1_ro_bins.data(),
            g_wss.l1_ro_ti.empty()   ? nullptr : g_wss.l1_ro_ti.data(),
            true, &max_b_clamp);
    }
#endif
    g_wss.l1_ro_valid_this_step = true;
    const double dt_ro = MPI_Wtime() - t0;
    if(charge_to_capture) {
        g_wss.wall_capture_s    += dt_ro;
        g_wss.wall_l1_capture_s += dt_ro;
    } else {
        g_wss.wall_ro_bins_s += dt_ro;
    }
    return true;
}

struct WsGravHookCtx {
    const particle_data        *P_t0    = nullptr;
    const gas_cell_data        *C_t0    = nullptr;
    const uint8_t              *has_gas = nullptr;
    int                         n_loc   = 0;
};

static inline double ws_grav_hook_dilation(const WsGravHookCtx *hctx, int cohort_idx)
{
    if(hctx && hctx->P_t0 && cohort_idx >= 0 && cohort_idx < hctx->n_loc) {
        return timestep_dilation_factor(cohort_idx, hctx->P_t0);
    }
    return 1.0;
}

static double ws_grav_hook_phys_dt(const void *vctx, int cohort_idx, int64_t ti_a, int64_t ti_b)
{
    const auto *hctx = static_cast<const WsGravHookCtx *>(vctx);
    const double dil = ws_grav_hook_dilation(hctx, cohort_idx);
    const double dt_code = (double)(ti_b - ti_a) * All.Timebase_interval * dil;
    return All.ComovingIntegrationOn ? (dt_code / DMAX(All.cf_hubble_a, 1.0e-30)) : dt_code;
}

static inline void ws_compute_mfv_kick_masses(const particle_data &p, const gas_cell_data &c,
                                              double &m_pred, double &m_new)
{
    m_pred = (double)p.Mass;
    m_new  = (double)p.Mass;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    double dm = (double)c.dMass;
    if(dm < -0.99 * (double)c.MassTrue) {dm = -0.99 * (double)c.MassTrue;}
    m_pred = (double)p.Mass;
    m_new  = (double)c.MassTrue + dm;
#else
    (void)c;
#endif
}

static void ws_grav_hook_nongrav_gas(const void *vctx, int cohort_idx,
                                     int64_t ti_a, int64_t ti_b,
                                     double dv_out[3])
{
    dv_out[0] = dv_out[1] = dv_out[2] = 0.0;
    const auto *hctx = static_cast<const WsGravHookCtx *>(vctx);
    if(!hctx || cohort_idx < 0 || cohort_idx >= hctx->n_loc) {return;}
    if(!hctx->has_gas || !hctx->has_gas[cohort_idx] || !hctx->P_t0 || !hctx->C_t0) {return;}
    const particle_data &p = hctx->P_t0[cohort_idx];
    const gas_cell_data &c = hctx->C_t0[cohort_idx];
    const double dil   = ws_grav_hook_dilation(hctx, cohort_idx);
    const double dt_gk = ::get_gravkick_factor((integertime)ti_a, (integertime)ti_b, -1, 0) * dil;
    const double dt_hk = ws_grav_hook_phys_dt(vctx, cohort_idx, ti_a, ti_b);
    double m_pred = (double)p.Mass, m_new = (double)p.Mass;
    ws_compute_mfv_kick_masses(p, c, m_pred, m_new);
    if(!(m_new > 0.0)) {return;}
    const Vec3<double> dv = eval_nongrav_gas_kick_delta(p, c, dt_gk, dt_hk, m_pred, m_new, All.cf_atime, 0);
    for(int d = 0; d < 3; ++d) {dv_out[d] = dv[d];}
}

#if defined(SINGLE_STAR_TIMESTEPPING) && (SINGLE_STAR_TIMESTEPPING > 0)
static bool ws_grav_hook_binary_superstep(const void *vctx, int cohort_idx, double dt_phys,
                                          double pos[3], double vel[3],
                                          double comp_dx_io[3], double comp_dv_io[3],
                                          double a_com_out[3])
{
    const auto *hctx = static_cast<const WsGravHookCtx *>(vctx);
    if(!hctx || !hctx->P_t0 || cohort_idx < 0 || cohort_idx >= hctx->n_loc || !(dt_phys > 0.0)) {return false;}
    particle_data p_tmp = hctx->P_t0[cohort_idx];
    for(int d = 0; d < 3; ++d) {
        p_tmp.Pos[d]     = (MyDouble)pos[d];
        p_tmp.Vel[d]     = (MyFloat)vel[d];
        p_tmp.comp_dx[d] = (MyDouble)comp_dx_io[d];
        p_tmp.comp_dv[d] = (MyDouble)comp_dv_io[d];
    }
    Vec3<double> kick_dv{}, drift_dx{};
    odeint_super_timestep(0, dt_phys, kick_dv, drift_dx, 1, &p_tmp);
    for(int d = 0; d < 3; ++d) {
        comp_dx_io[d] = (double)p_tmp.comp_dx[d];
        comp_dv_io[d] = (double)p_tmp.comp_dv[d];
        pos[d]       += drift_dx[d];
        vel[d]       += kick_dv[d];
        a_com_out[d]  = (double)p_tmp.COM_GravAccel[d];
    }
    return true;
}
#endif

static void ws_grav_hook_boris(const double u[3], const double a_non_cor[3],
                               double dt_phys, int phi_coord, double omega,
                               double a_cor_out[3], bool *det_ok)
{
    a_cor_out[0] = a_cor_out[1] = a_cor_out[2] = 0.0;
    const int ph = (phi_coord == 2) ? 2 : 1;
    double cx = 0.0, cph = 0.0;
    shearing_sheet_coriolis_boris_accel(u[0], u[ph], a_non_cor[0], a_non_cor[ph],
                                        dt_phys, omega, &cx, &cph);
    const bool fin = std::isfinite(cx) && std::isfinite(cph);
    if(det_ok) {*det_ok = fin;}
    if(fin) {
        a_cor_out[0]  = cx;
        a_cor_out[ph] = cph;
    }
}

static double ws_grav_hook_gravkick(const void *vctx, int cohort_idx, int64_t ti_a, int64_t ti_b)
{
    const auto *hctx = static_cast<const WsGravHookCtx *>(vctx);
    return ::get_gravkick_factor((integertime)ti_a, (integertime)ti_b, -1, 0) * ws_grav_hook_dilation(hctx, cohort_idx);
}

static double ws_grav_hook_drift(const void *vctx, int cohort_idx, int64_t ti_a, int64_t ti_b)
{
    const auto *hctx = static_cast<const WsGravHookCtx *>(vctx);
    return ::get_drift_factor((integertime)ti_a, (integertime)ti_b, -1, 0) * ws_grav_hook_dilation(hctx, cohort_idx);
}

struct WsNeuralPotResult {
    bool     used               = false;
    uint64_t pot_gen_used       = 0ULL;
    bool     pot_gen_superseded = false;
    ml_neural_pot::RolloutDiag diag{};
    std::vector<double> x_t1, y_t1, z_t1;
    std::vector<double> v_pre_x, v_pre_y, v_pre_z;
    std::vector<double> v_roll_x, v_roll_y, v_roll_z;
    std::vector<double> a_grav_x, a_grav_y, a_grav_z;
    std::vector<double> dtk_excess;
    std::vector<int64_t> dti_sub;
    std::vector<double> jerk_x, jerk_y, jerk_z;
    std::vector<double> com_grav_x, com_grav_y, com_grav_z;
    std::vector<double> comp_dx1, comp_dy1, comp_dz1;
    std::vector<double> comp_dvx1, comp_dvy1, comp_dvz1;
};

static void ws_l1_bind_pot_context(int s, uint64_t pgen, bool is_reset)
{
    if(s < 0 || s >= WS_NL1) {return;}
    uint64_t ctx = 0ULL;
    if(is_reset) {
        g_wss.l1_pot_binding_set[s] = false;
        g_wss.l1_pot_gen_bound[s]   = 0ULL;
        g_wss.l1_cap_slots[s].active = false;
        g_wss.l1_cap_slots[s].rows.clear();
        g_wss.l1_cap_slots[s].global_keys.clear();
        ctx = 0x504f545253540000ULL ^ (++g_wss.l1_pot_ctx_epoch * 0x9e3779b97f4a7c15ULL);
    } else {
        g_wss.l1_pot_binding_set[s] = true;
        g_wss.l1_pot_gen_bound[s]   = pgen;
        ctx = 0x504f5442494e4400ULL ^ ((pgen + 1ULL) * 0x9e3779b97f4a7c15ULL) ^ 0x47414c494c454f39ULL;
    }
    if(ctx == 0ULL) {ctx = 1ULL;}
    for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
        const int op = WS_N_OPS_L0 + ws_l1_op_sub(2, cls);
        if(g_wss.op_id[op] >= 0) {ml_schema_dag::set_slot_encoding_context(g_wss.op_id[op], s, ctx);}
    }
}

static void ws_sync_neural_pot_published_frame(void)
{
#if ML_ANY_GRAVITY_ACTIVE
    if(g_wss.op_id[WS_OP_L1_POT] < 0) {return;}
    uint64_t pgen = 0, pcm = 0, ptok = 0, pctx = 0;
    const bool have = ml_schema_dag::get_slot_published_info(g_wss.op_id[WS_OP_L1_POT], 0, pgen, pcm, ptok, &pctx);
    uint64_t loc_gen = (have && pcm != 0ULL) ? pgen : 0ULL;
    uint64_t min_gen = 0ULL;
    MPI_Allreduce(&loc_gen, &min_gen, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
    if(min_gen > 0ULL) {
        const uint64_t prev_pub_gen = g_wss.l1_pot_last_pub_gen;
        g_wss.l1_pot_last_pub_gen = min_gen;
        /* Bind pending frame strictly when published context hash matches pending frame hash. */
        int ctx_ok_loc = (have && pgen == min_gen && pctx != 0ULL &&
                          pctx == g_wss.l1_pot_frame_pending_tok &&
                          g_wss.l1_pot_frame_pending.valid) ? 1 : 0;
        int ctx_ok_all = 0;
        MPI_Allreduce(&ctx_ok_loc, &ctx_ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(ctx_ok_all &&
           (!g_wss.l1_pot_frame_active.valid || min_gen > g_wss.l1_pot_frame_active.generation)) {
            g_wss.l1_pot_frame_active         = g_wss.l1_pot_frame_pending;
            g_wss.l1_pot_frame_active.generation = min_gen;
            g_wss.l1_pot_frame_active_is_full = g_wss.l1_pot_frame_pending_is_full;
            if(g_wss.l1_pot_frame_pending_is_full) {
                g_wss.l1_pot_full_dti_ceil = g_wss.l1_pot_pending_full_dti_ceil;
                g_wss.l1_pot_full_top_bin  = g_wss.l1_pot_pending_full_top_bin;
            }
            for(int s = 0; s < WS_NL1; ++s) {
                if(g_wss.l1_cap_suppressed_backoff[s]) {
                    g_wss.l1_cap_suppressed_backoff[s] = false;
                    g_wss.l1_cap_backoff_gap[s]        = 1;
                    g_wss.l1_next_cap_substep[s]       = 0;
                }
            }
            g_wss.l1_pot_retrain_needed       = false;
            g_wss.l1_pot_accum_rows           = 0;
            g_wss.l1_pot_accum_ti0            = -1;
        } else if(!ctx_ok_all &&
                  (!g_wss.l1_pot_frame_active.valid || min_gen > g_wss.l1_pot_frame_active.generation)) {
            /* Published generation moved past active frame with mismatched context hash: schedule retrain.
             * Reset accumulation counter only once when a newly observed mismatched generation arrives
             * so small-cohort replacement accumulation is never wiped on subsequent syncs. */
            g_wss.l1_pot_retrain_needed = true;
            if(min_gen > prev_pub_gen) {
                g_wss.l1_pot_accum_rows = 0;
                g_wss.l1_pot_accum_ti0  = -1;
            }
        }
    }
#endif
}

static inline bool ws_extract_grav_sr_part(const particle_data &p, const gas_cell_data *c, double aout[3])
{
    aout[0] = (double)p.GravAccel[0];
    aout[1] = (double)p.GravAccel[1];
    aout[2] = (double)p.GravAccel[2];
#ifdef BOX_SHEARING
    if(g_wss.pre_coriolis_ti == All.Ti_Current && !g_wss.pre_coriolis_grav.empty()) {
        const WsIdentKey key{(uint64_t)p.ID, (uint64_t)p.ID_child_number,
                             (uint64_t)p.ID_generation, (int32_t)p.Type, 0};
        auto it = std::lower_bound(g_wss.pre_coriolis_grav.begin(), g_wss.pre_coriolis_grav.end(), key,
                                   [](const std::pair<WsIdentKey, Vec3<double>> &e, const WsIdentKey &k) {
                                       return ws_ident_less(e.first, k);
                                   });
        if(it != g_wss.pre_coriolis_grav.end() && ws_ident_eq(it->first, key)) {
            aout[0] = it->second[0];
            aout[1] = it->second[1];
            aout[2] = it->second[2];
            return std::isfinite(aout[0]) && std::isfinite(aout[1]) && std::isfinite(aout[2]);
        }
    }
    {
        /* Fallback algebraic 2x2 inverse of shearing_sheet_coriolis_boris_accel when not cached. */
        const int ph = BOX_SHEARING_PHI_COORDINATE;
        const double omega = BOX_SHEARING_OMEGA_BOX_CENTER;
        const double dt_p = get_particle_timestep_in_physical(0, const_cast<particle_data *>(&p));
        double ng_x = 0.0, ng_ph = 0.0;
        if(p.Type == 0 && c != nullptr) {
            ng_x  += (double)c->HydroAccel[0];
            ng_ph += (double)c->HydroAccel[ph];
#ifdef TURB_DRIVING
            ng_x  += (double)c->TurbAccel[0];
            ng_ph += (double)c->TurbAccel[ph];
#endif
#ifdef RT_RAD_PRESSURE_OUTPUT
            ng_x  += (double)c->Rad_Accel[0];
            ng_ph += (double)c->Rad_Accel[ph];
#endif
        }
        if(dt_p <= 0.0) {
            const double ux  = (p.Type == 0 && c != nullptr) ? (double)c->VelPred[0]  : (double)p.Vel[0];
            const double uph = (p.Type == 0 && c != nullptr) ? (double)c->VelPred[ph] : (double)p.Vel[ph];
            aout[0]  -=  2.0 * omega * uph;
            aout[ph] -= -2.0 * omega * ux;
        } else {
            const double ux  = (double)p.Vel[0];
            const double uph = (double)p.Vel[ph];
            const double t = omega * dt_p;
            const double s = (2.0 * t) / (1.0 + t * t);
            const double cx  =  (s / dt_p) * (uph - t * ux);
            const double cph = -(s / dt_p) * (ux  + t * uph);
            const double rx  = (aout[0]  + ng_x)  - cx;
            const double rph = (aout[ph] + ng_ph) - cph;
            const double a_tot_non_x  = rx - t * rph;
            const double a_tot_non_ph = t * rx + rph;
            aout[0]  = a_tot_non_x  - ng_x;
            aout[ph] = a_tot_non_ph - ng_ph;
        }
    }
#else
    (void)c;
#endif
    return std::isfinite(aout[0]) && std::isfinite(aout[1]) && std::isfinite(aout[2]);
}

static inline bool ws_eval_symp_close_dv(const particle_data &p, const double ar[3],
                                         double dtk_ex, integertime dti_sub,
                                         integertime t0_win, integertime t1_win,
                                         double dv_out[3])
{
    if(!ws_symp_close_eligible(p) || !std::isfinite(dtk_ex)) {return false;}
    double a_nat[3];
    if(!ws_extract_grav_sr_part(p, nullptr, a_nat)) {return false;}
    const double da[3] = {a_nat[0] - ar[0], a_nat[1] - ar[1], a_nat[2] - ar[2]};
#ifdef BOX_SHEARING
    {
        const integertime dti_m = (t1_win > t0_win) ? (t1_win - t0_win) : p.dt_step;
        const integertime t_mid = t1_win - dti_m / 2;
        const double dil   = timestep_dilation_factor(0, &p);
        const double dtk_m = get_gravkick_factor(t_mid, t1_win, -1, 0) * dil;
        const double dt_unit = unit_integertime_in_physical(0, const_cast<particle_data *>(&p));
        const double dt_m  = (double)dti_m * dt_unit;
        const double omega = BOX_SHEARING_OMEGA_BOX_CENTER;
        if(dtk_m > 0.0 && dt_m > 0.0 && omega != 0.0) {
            const double dtk_s = dtk_m - dtk_ex;
            const double dt_s  = (dti_sub > 0) ? ((double)dti_sub * dt_unit) : (dt_m * (dtk_s / dtk_m));
            const int ph = BOX_SHEARING_PHI_COORDINATE;
            const int zc = 3 - ph;
            /* Canonical shearing-box Boris response to da = a_nat - a_roll at zero velocity. */
            double cm_x = 0.0, cm_p = 0.0, cs_x = 0.0, cs_p = 0.0;
            shearing_sheet_coriolis_boris_accel(0.0, 0.0, da[0], da[ph], dt_m, omega, &cm_x, &cm_p);
            shearing_sheet_coriolis_boris_accel(0.0, 0.0, da[0], da[ph], dt_s, omega, &cs_x, &cs_p);
            dv_out[0]  = dtk_s * (da[0]  + cs_x) - dtk_m * (da[0]  + cm_x);
            dv_out[ph] = dtk_s * (da[ph] + cs_p) - dtk_m * (da[ph] + cm_p);
            dv_out[zc] = -dtk_ex * da[zc];
            return std::isfinite(dv_out[0]) && std::isfinite(dv_out[1]) && std::isfinite(dv_out[2]);
        }
    }
#else
    (void)dti_sub;
    (void)t0_win;
    (void)t1_win;
#endif
    dv_out[0] = -dtk_ex * da[0];
    dv_out[1] = -dtk_ex * da[1];
    dv_out[2] = -dtk_ex * da[2];
    return std::isfinite(dv_out[0]) && std::isfinite(dv_out[1]) && std::isfinite(dv_out[2]);
}

/* Pure on-the-fly ML direct live (Pos, GravAccel) sampling for Head::Potential (WS_OP_L1_POT).
 * Runs strictly O(N_active) on promoted L1 particles, computes live Galilean |a|^2-weighted
 * center x0_a2, scale-covariant acceleration-weighted geometric radius r_a2 & unweighted RMS a0,
 * stratifies across 8 empirical log-radius bins with uniform row weights + 7 bbox extrema,
 * and queues idle-GPU training immediately (collective-safe for 0-particle ranks). */
static void ws_submit_live_neural_pot_samples(const std::vector<int> &active_idx, integertime ref_dti_ceil,
                                              const double *precomputed_x0 = nullptr)
{
#if !ML_ANY_GRAVITY_ACTIVE
    (void)active_idx; (void)ref_dti_ceil; (void)precomputed_x0;
    return;
#else
    if(g_ml_whole_state_mode_param != 2 || g_wss.op_id[WS_OP_L1_POT] < 0) {return;}
    ws_sync_neural_pot_published_frame();

    int pend_loc = ml_schema_dag::slot_has_pending_work(g_wss.op_id[WS_OP_L1_POT], 0) ? 1 : 0;
    int pend_glob = 0;
    MPI_Allreduce(&pend_loc, &pend_glob, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(pend_glob != 0) {return;}

    const bool need_full_upgrade = (precomputed_x0 != nullptr) &&
                                   (!g_wss.l1_pot_frame_active_is_full ||
                                    (g_wss.l1_pot_full_top_bin > 0 && g_wss.ro_top_bin > g_wss.l1_pot_full_top_bin));
    const bool need_train = (g_wss.l1_pot_last_pub_gen == 0ULL) ||
                            !g_wss.l1_pot_frame_active.valid ||
                            need_full_upgrade ||
                            g_wss.l1_pot_retrain_needed;
    if(!need_train) {return;}

    /* Never append a full-hierarchy seed into a previously opened partial mid-step accumulation frame. */
    if(precomputed_x0 != nullptr && g_wss.l1_pot_accum_rows > 0 && !g_wss.l1_pot_frame_pending_is_full) {
        g_wss.l1_pot_accum_rows = 0;
        g_wss.l1_pot_accum_ti0  = -1;
    }

    const int n_act = (int)active_idx.size();
    const integertime pot_accum_max_dt = (ref_dti_ceil <= TIMEBASE / 2) ? (2 * ref_dti_ceil) : TIMEBASE;
    if(g_wss.l1_pot_accum_rows > 0 && g_wss.l1_pot_accum_ti0 >= 0 &&
       pot_accum_max_dt > 0 && (All.Ti_Current - g_wss.l1_pot_accum_ti0) > pot_accum_max_dt) {
        /* 20% holdout requires >= 8 holdout rows (>= 40 total); 48 gives safe margin before resetting. */
        if(g_wss.l1_pot_accum_rows >= 48) {
            long long dc_exp = 0, rr_exp = 0;
            ghost_exchange_topology_stamp(&dc_exp, &rr_exp);
            const uint64_t topo_exp = ml_engine_pack_topology_epoch(dc_exp, rr_exp);
            int trig_loc = ml_schema_dag::trigger_freeze_attempt(g_wss.op_id[WS_OP_L1_POT], 0, 1536, topo_exp, false, 0ULL) ? 1 : 0;
            int trig_glob = 0;
            MPI_Allreduce(&trig_loc, &trig_glob, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
            g_wss.l1_pot_accum_rows = 0;
            g_wss.l1_pot_accum_ti0  = -1;
            if(trig_glob) {
                g_wss.l1_pot_last_freeze_rows   = g_wss.l1_pot_rows_submitted;
                g_wss.l1_pot_retrain_min_n      = 0;
                g_wss.l1_pot_retrain_wait_skips = 0;
                return;
            }
        } else {
            g_wss.l1_pot_accum_rows = 0;
            g_wss.l1_pot_accum_ti0  = -1;
        }
    }
    const bool reuse_pending_frame = (g_wss.l1_pot_accum_rows > 0 &&
                                      g_wss.l1_pot_frame_pending.valid &&
                                      g_wss.l1_pot_frame_pending_tok != 0ULL);
    if(!reuse_pending_frame && g_wss.l1_pot_retrain_min_n > 0) {
        long long n_cand_loc = (long long)n_act, n_cand_glob = 0;
        MPI_Allreduce(&n_cand_loc, &n_cand_glob, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        if(n_cand_glob < g_wss.l1_pot_retrain_min_n) {
            if(++g_wss.l1_pot_retrain_wait_skips < 16) {return;}
            g_wss.l1_pot_retrain_min_n = 0;
            g_wss.l1_pot_retrain_wait_skips = 0;
        }
    }
    double x0[3] = {0.0, 0.0, 0.0};
    double rmax_glob = 0.0;
    double r0 = 0.0;
    double a0 = 0.0;

    if(reuse_pending_frame) {
        x0[0] = g_wss.l1_pot_frame_pending.x0[0];
        x0[1] = g_wss.l1_pot_frame_pending.x0[1];
        x0[2] = g_wss.l1_pot_frame_pending.x0[2];
        r0    = g_wss.l1_pot_frame_pending.r0;
        a0    = g_wss.l1_pot_frame_pending.a0;
        double rmax_loc = 0.0;
        for(int a = 0; a < n_act; ++a) {
            const int i = active_idx[(size_t)a];
            if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
            double dx = (double)P[i].Pos[0] - x0[0];
            double dy = (double)P[i].Pos[1] - x0[1];
            double dz = (double)P[i].Pos[2] - x0[2];
            NEAREST_XYZ(dx, dy, dz, -1);
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            if(std::isfinite(r) && r > rmax_loc) {rmax_loc = r;}
        }
        MPI_Allreduce(&rmax_loc, &rmax_glob, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if(!(rmax_glob > 0.0)) {rmax_glob = r0;}
    } else {
        if(precomputed_x0 != nullptr &&
           std::isfinite(precomputed_x0[0]) && std::isfinite(precomputed_x0[1]) && std::isfinite(precomputed_x0[2])) {
            x0[0] = precomputed_x0[0];
            x0[1] = precomputed_x0[1];
            x0[2] = precomputed_x0[2];
        } else {
            /* Pass 1: empirical mass-weighted cohort origin x0 (handling periodic wrap cleanly). */
            double anchor_loc[4] = {0.0, 0.0, 0.0, 0.0};
            for(int a = 0; a < n_act; ++a) {
                const int i = active_idx[(size_t)a];
                if(i >= 0 && i < NumPart && P[i].Mass > 0.0) {
                    anchor_loc[0] = (double)P[i].Pos[0];
                    anchor_loc[1] = (double)P[i].Pos[1];
                    anchor_loc[2] = (double)P[i].Pos[2];
                    anchor_loc[3] = 1.0;
                    break;
                }
            }
            int src_rank_loc = (anchor_loc[3] > 0.5) ? ThisTask : NTask;
            int src_rank_glob = NTask;
            MPI_Allreduce(&src_rank_loc, &src_rank_glob, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
            if(src_rank_glob >= NTask) {return;}
            MPI_Bcast(anchor_loc, 3, MPI_DOUBLE, src_rank_glob, MPI_COMM_WORLD);

            double com_loc[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for(int a = 0; a < n_act; ++a) {
                const int i = active_idx[(size_t)a];
                if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
                double dx = (double)P[i].Pos[0] - anchor_loc[0];
                double dy = (double)P[i].Pos[1] - anchor_loc[1];
                double dz = (double)P[i].Pos[2] - anchor_loc[2];
                NEAREST_XYZ(dx, dy, dz, -1);
                const double m = (double)P[i].Mass;
                com_loc[0] += m * dx; com_loc[1] += m * dy; com_loc[2] += m * dz;
                com_loc[3] += m;
                com_loc[4] += 1.0;
                double ag[3];
                const gas_cell_data *ci = (P[i].Type == 0 && CellP != nullptr && i < N_gas) ? &CellP[i] : nullptr;
                if(ws_extract_grav_sr_part(P[i], ci, ag)) {
                    const double wa2 = m * (ag[0] * ag[0] + ag[1] * ag[1] + ag[2] * ag[2]);
                    if(std::isfinite(wa2) && wa2 > 0.0) {
                        com_loc[5] += wa2 * dx; com_loc[6] += wa2 * dy; com_loc[7] += wa2 * dz;
                        com_loc[8] += wa2;
                    }
                }
            }
            double com_glob[9]{};
            MPI_Allreduce(com_loc, com_glob, 9, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            if(!(com_glob[3] > 0.0) || com_glob[4] < 2.0) {return;}

            /* Scale-free Galilean |a|^2-weighted potential center (cohort-radius invariant across S=2..32). */
            if(com_glob[8] > 0.0 && std::isfinite(com_glob[8])) {
                x0[0] = anchor_loc[0] + com_glob[5] / com_glob[8];
                x0[1] = anchor_loc[1] + com_glob[6] / com_glob[8];
                x0[2] = anchor_loc[2] + com_glob[7] / com_glob[8];
            } else {
                x0[0] = anchor_loc[0] + com_glob[0] / com_glob[3];
                x0[1] = anchor_loc[1] + com_glob[1] / com_glob[3];
                x0[2] = anchor_loc[2] + com_glob[2] / com_glob[3];
            }
            {
                Vec3<MyDouble> x0_wrap{(MyDouble)x0[0], (MyDouble)x0[1], (MyDouble)x0[2]};
                (void)box_wrap_position_to_primary_image(x0_wrap);
                x0[0] = (double)x0_wrap[0]; x0[1] = (double)x0_wrap[1]; x0[2] = (double)x0_wrap[2];
            }
        }

        /* Pass 2: empirical max radius r_max and empirical RMS short-range acceleration a0. */
        double rmax_loc = 0.0;
        double asq_loc[2] = {0.0, 0.0};
        for(int a = 0; a < n_act; ++a) {
            const int i = active_idx[(size_t)a];
            if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
            double dx = (double)P[i].Pos[0] - x0[0];
            double dy = (double)P[i].Pos[1] - x0[1];
            double dz = (double)P[i].Pos[2] - x0[2];
            NEAREST_XYZ(dx, dy, dz, -1);
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            if(std::isfinite(r) && r > rmax_loc) {rmax_loc = r;}
            double ag[3];
            const gas_cell_data *ci = (P[i].Type == 0 && CellP != nullptr && i < N_gas) ? &CellP[i] : nullptr;
            if(ws_extract_grav_sr_part(P[i], ci, ag)) {
                asq_loc[0] += ag[0] * ag[0] + ag[1] * ag[1] + ag[2] * ag[2];
                asq_loc[1] += 1.0;
            }
        }
        double asq_glob[2]{};
        MPI_Allreduce(&rmax_loc, &rmax_glob, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(asq_loc, asq_glob, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        if(!(rmax_glob > 0.0) || !(asq_glob[1] >= 2.0)) {return;}
        a0 = sqrt(asq_glob[0] / (3.0 * asq_glob[1]));
        if(!(a0 > 1.0e-30) || !std::isfinite(a0)) {return;}

        /* Compute scale-covariant, acceleration-weighted geometric radius r_a2 so MultiAsinhRadial
         * input coordinates stay well-conditioned across single-cusp and multi-halo hierarchies. */
        double ra2_loc[2] = {0.0, 0.0};
        const double r_floor = 1.0e-6 * rmax_glob;
        for(int a = 0; a < n_act; ++a) {
            const int i = active_idx[(size_t)a];
            if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
            double dx = (double)P[i].Pos[0] - x0[0];
            double dy = (double)P[i].Pos[1] - x0[1];
            double dz = (double)P[i].Pos[2] - x0[2];
            NEAREST_XYZ(dx, dy, dz, -1);
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            double ag[3];
            const gas_cell_data *ci = (P[i].Type == 0 && CellP != nullptr && i < N_gas) ? &CellP[i] : nullptr;
            if(ws_extract_grav_sr_part(P[i], ci, ag)) {
                const double wa2 = (double)P[i].Mass * (ag[0] * ag[0] + ag[1] * ag[1] + ag[2] * ag[2]);
                if(std::isfinite(wa2) && wa2 > 0.0) {
                    ra2_loc[0] += wa2 * log(DMAX(r_floor, r));
                    ra2_loc[1] += wa2;
                }
            }
        }
        double ra2_glob[2]{};
        MPI_Allreduce(ra2_loc, ra2_glob, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        r0 = (ra2_glob[1] > 0.0 && std::isfinite(ra2_glob[0]) && std::isfinite(ra2_glob[1]))
             ? exp(ra2_glob[0] / ra2_glob[1])
             : (0.05 * rmax_glob);
        if(!(r0 > 0.0) || !std::isfinite(r0) || r0 > rmax_glob) {r0 = 0.05 * rmax_glob;}
        /* On mid-step retrains (precomputed_x0 == nullptr) when a full-hierarchy frame already exists,
         * retain its empirical normalization scales (r0, a0) without inflating ref_dti_ceil or
         * full-cohort provenance; the next full step automatically upgrades coverage back to full. */
        if(precomputed_x0 == nullptr && g_wss.l1_pot_frame_active.valid &&
           g_wss.l1_pot_frame_active_is_full &&
           g_wss.l1_pot_frame_active.r0 > 0.0 && g_wss.l1_pot_frame_active.a0 > 0.0) {
            r0 = g_wss.l1_pot_frame_active.r0;
            a0 = g_wss.l1_pot_frame_active.a0;
        }
    }
    const double inv_r0 = 1.0 / r0;
    const double inv_a0 = 1.0 / a0;

    /* Pass 3: 8-bin empirical log-radius stratified sample selection spanning [0.1*r0, rmax]
     * plus guaranteed inclusion of the 7 local displacement extrema particles (6 bbox + max r)
     * so [lower, upper] covers the promoted cohort without subsampling-induced OOD rejections. */
    constexpr int kNBins = 8;
    int bin_cnt[kNBins]{};
    const double r_bin_lo = DMAX(1.0e-6 * rmax_glob, DMIN(0.1 * r0, 0.5 * rmax_glob));
    const double lr_lo    = log(r_bin_lo);
    const double lr_span  = DMAX(1.0e-6, log(DMAX(r_bin_lo * 1.0001, rmax_glob)) - lr_lo);
    auto rad_bin = [&](double r) -> int {
        const double lr = log(DMAX(r_bin_lo, r));
        int b = (int)floor(((lr - lr_lo) / lr_span) * (double)kNBins);
        if(b < 0) {b = 0;} else if(b >= kNBins) {b = kNBins - 1;}
        return b;
    };
    int ext_a[7] = {-1, -1, -1, -1, -1, -1, -1};
    double ext_v[7] = { 1.0e300, -1.0e300,  1.0e300, -1.0e300,  1.0e300, -1.0e300, -1.0};
    for(int a = 0; a < n_act; ++a) {
        const int i = active_idx[(size_t)a];
        if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
        double dx = (double)P[i].Pos[0] - x0[0];
        double dy = (double)P[i].Pos[1] - x0[1];
        double dz = (double)P[i].Pos[2] - x0[2];
        NEAREST_XYZ(dx, dy, dz, -1);
        const double r = sqrt(dx * dx + dy * dy + dz * dz);
        bin_cnt[rad_bin(r)]++;
        if(dx < ext_v[0]) {ext_v[0] = dx; ext_a[0] = a;}
        if(dx > ext_v[1]) {ext_v[1] = dx; ext_a[1] = a;}
        if(dy < ext_v[2]) {ext_v[2] = dy; ext_a[2] = a;}
        if(dy > ext_v[3]) {ext_v[3] = dy; ext_a[3] = a;}
        if(dz < ext_v[4]) {ext_v[4] = dz; ext_a[4] = a;}
        if(dz > ext_v[5]) {ext_v[5] = dz; ext_a[5] = a;}
        if(std::isfinite(r) && r > ext_v[6]) {ext_v[6] = r; ext_a[6] = a;}
    }
    const int loc_target = std::max(64, (int)(WS_L1_POT_N_TARGET / (long long)std::max(1, NTask)));
    int n_pop = 0;
    for(int b = 0; b < kNBins; ++b) {if(bin_cnt[b] > 0) {n_pop++;}}

    std::vector<double> pot_vals;
    std::vector<ml_schema_dag::SampleRowMeta> pot_metas;
    if(n_pop > 0) {
        int q_b[kNBins]{}, str_b[kNBins]{}, seen_b[kNBins]{}, taken_b[kNBins]{};
        int rem = loc_target;
        for(int b = 0; b < kNBins; ++b) {
            if(bin_cnt[b] > 0) {
                q_b[b] = std::min(bin_cnt[b], loc_target / n_pop);
                rem -= q_b[b];
            }
        }
        for(int b = 0; b < kNBins && rem > 0; ++b) {
            const int add = std::min(rem, std::max(0, bin_cnt[b] - q_b[b]));
            q_b[b] += add; rem -= add;
        }
        for(int b = 0; b < kNBins; ++b) {
            str_b[b] = (q_b[b] > 0 && bin_cnt[b] > q_b[b]) ? (bin_cnt[b] / q_b[b]) : 1;
        }

        pot_vals.reserve((size_t)(loc_target + 7) * 7u);
        pot_metas.reserve((size_t)(loc_target + 7));
        for(int a = 0; a < n_act; ++a) {
            const int i = active_idx[(size_t)a];
            if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
            double dx = (double)P[i].Pos[0] - x0[0];
            double dy = (double)P[i].Pos[1] - x0[1];
            double dz = (double)P[i].Pos[2] - x0[2];
            NEAREST_XYZ(dx, dy, dz, -1);
            const int b = rad_bin(sqrt(dx * dx + dy * dy + dz * dz));
            const int sidx = seen_b[b]++;
            bool is_ext = false;
            for(int e = 0; e < 7; ++e) {if(ext_a[e] == a) {is_ext = true; break;}}
            if(!is_ext && (taken_b[b] >= q_b[b] || (sidx % str_b[b]) != 0)) {continue;}
            double ag[3];
            const gas_cell_data *ci = (P[i].Type == 0 && CellP != nullptr && i < N_gas) ? &CellP[i] : nullptr;
            if(!ws_extract_grav_sr_part(P[i], ci, ag)) {continue;}
            const double tx = dx * inv_r0, ty = dy * inv_r0, tz = dz * inv_r0;
            const double gx = ag[0] * inv_a0, gy = ag[1] * inv_a0, gz = ag[2] * inv_a0;
            if(!std::isfinite(tx) || !std::isfinite(ty) || !std::isfinite(tz) ||
               !std::isfinite(gx) || !std::isfinite(gy) || !std::isfinite(gz)) {continue;}
            /* Uniform row weights pair with Head::Potential's exact relative-magnitude Huber loss
             * |a_pred - gt| / sqrt(|gt|^2 + 0.04) across all radii and binary/cusp dynamic ranges. */
            const double w_row = 1.0;
            /* 7 doubles/row: [x, y, z, gx, gy, gz, weight] matching value_targets=0, gradient_targets=3 */
            pot_vals.push_back(tx); pot_vals.push_back(ty); pot_vals.push_back(tz);
            pot_vals.push_back(gx); pot_vals.push_back(gy); pot_vals.push_back(gz);
            pot_vals.push_back(w_row);
            ml_schema_dag::SampleRowMeta pm{};
            pm.observation = {1ULL, (uint64_t)ThisTask, g_wss.obs_seq++};
            pm.group       = {1ULL, 1ULL, 0ULL, (uint64_t)P[i].ID};
            pm.route       = 0ULL;
            pm.ti_begin    = (uint64_t)All.Ti_Current;
            pm.dti         = 1ULL;
            pm.weight      = w_row;
            pm.flags       = ml_freeze::Eligible;
            pot_metas.push_back(pm);
            if(!is_ext) {taken_b[b]++;}
        }
    }

    long long np_loc = (long long)pot_metas.size(), np_glob = 0;
    MPI_Allreduce(&np_loc, &np_glob, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if(np_glob <= 0) {return;}

    if(!reuse_pending_frame) {
        /* Bind exact empirical frame to pending Head::Potential training attempt across all ranks. */
        uint64_t fhash = 0x504f544652414d45ULL ^ (++g_wss.l1_pot_ctx_epoch * 0x9e3779b97f4a7c15ULL);
        if(fhash == 0ULL) {fhash = 1ULL;}
        ml_schema_dag::set_slot_encoding_context(g_wss.op_id[WS_OP_L1_POT], 0, fhash);

        g_wss.l1_pot_frame_pending            = ml_neural_pot::NeuralPotFrame{};
        g_wss.l1_pot_frame_pending.generation = g_wss.l1_pot_last_pub_gen + 1ULL;
        g_wss.l1_pot_frame_pending.x0[0]      = x0[0];
        g_wss.l1_pot_frame_pending.x0[1]      = x0[1];
        g_wss.l1_pot_frame_pending.x0[2]      = x0[2];
        g_wss.l1_pot_frame_pending.r0           = r0;
        g_wss.l1_pot_frame_pending.a0           = a0;
        g_wss.l1_pot_frame_pending.ref_dti_ceil = (int64_t)ref_dti_ceil;
        g_wss.l1_pot_frame_pending.valid        = true;
        g_wss.l1_pot_frame_pending_is_full      = (precomputed_x0 != nullptr);
        if(precomputed_x0 != nullptr) {
            g_wss.l1_pot_pending_full_dti_ceil  = ref_dti_ceil;
            g_wss.l1_pot_pending_full_top_bin   = g_wss.ro_top_bin;
        }
        g_wss.l1_pot_frame_pending_tok          = fhash;
        g_wss.l1_pot_accum_ti0                  = All.Ti_Current;
    }

    long long dc = 0, rr = 0;
    ghost_exchange_topology_stamp(&dc, &rr);
    const uint64_t topo = ml_engine_pack_topology_epoch(dc, rr);
    if(np_loc > 0) {
        (void)ml_schema_dag::submit_samples(g_wss.op_id[WS_OP_L1_POT], 0, pot_vals.data(), false,
                                            pot_metas.data(), (uint64_t)np_loc,
                                            (uint64_t)std::max(1, n_act),
                                            topo, nullptr);
    }
    g_wss.l1_pot_rows_submitted += np_glob;
    g_wss.l1_pot_accum_rows     += np_glob;
    /* Accumulate >= 1024 rows across substeps on mid-step retrains (preventing narrow single-substep
     * overfitting when a full-hierarchy model already exists), >= 512 on non-full-step cold starts
     * (clamped for small boxes), and >= 64 on full-step seeds. */
    const long long cold_substep_min =
        std::min<long long>(512LL, std::max<long long>(64LL, (long long)(All.TotNumPart / 4)));
    const long long min_freeze_rows = (precomputed_x0 != nullptr) ? 64LL
                                    : ((g_wss.l1_pot_last_pub_gen > 0ULL &&
                                        g_wss.l1_pot_frame_active.valid &&
                                        g_wss.l1_pot_frame_active_is_full)
                                       ? 1024LL : cold_substep_min);
    if(g_wss.l1_pot_accum_rows >= min_freeze_rows) {
        /* Use Engine 1's clean monotonic request token (custom_req_tok = 0ULL); frame identity is bound
         * via pool_context_hash = fhash, and trigger status is MPI_LOR-synced across all ranks. */
        int trig_loc = ml_schema_dag::trigger_freeze_attempt(g_wss.op_id[WS_OP_L1_POT], 0, 1536, topo, false, 0ULL) ? 1 : 0;
        int trig_glob = 0;
        MPI_Allreduce(&trig_loc, &trig_glob, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if(trig_glob) {
            g_wss.l1_pot_last_freeze_rows = g_wss.l1_pot_rows_submitted;
            g_wss.l1_pot_accum_rows       = 0;
            g_wss.l1_pot_accum_ti0        = -1;
            g_wss.l1_pot_retrain_min_n    = 0;
            g_wss.l1_pot_retrain_wait_skips = 0;
        }
    }
#endif
}

static bool ws_run_neural_pot_rollout_collective(
    const std::vector<particle_data> &P_t0,
    const std::vector<gas_cell_data> &C_t0,
    const std::vector<uint8_t> &has_gas,
    const std::vector<uint8_t> &herm_elig_in,
    const std::vector<integertime> &dti_in,
    integertime t0, integertime t1, integertime dti_l1, int S_sub,
    bool pm_kick_open, double dtk_pm_open,
    bool pot_binding_enforced, uint64_t required_pot_gen,
    double max_rollout_ms,
    WsNeuralPotResult &res)
{
    res = WsNeuralPotResult{};
#if !ML_ANY_GRAVITY_ACTIVE
    (void)P_t0; (void)C_t0; (void)has_gas; (void)herm_elig_in; (void)dti_in;
    (void)t0; (void)t1; (void)dti_l1; (void)S_sub;
    (void)pm_kick_open; (void)dtk_pm_open;
    (void)pot_binding_enforced; (void)required_pot_gen; (void)max_rollout_ms;
    return false;
#else
    ws_sync_neural_pot_published_frame();
    if(g_wss.op_id[WS_OP_L1_POT] < 0) {return false;}

    ml_schema_dag::SchemaModelLease pot_lease{};
    uint64_t pgen = 0, pcm = 0, ptok = 0;
    const bool have = ml_schema_dag::get_slot_published_info(g_wss.op_id[WS_OP_L1_POT], 0, pgen, pcm, ptok);
    const bool match_ok = (!pot_binding_enforced) || (required_pot_gen == 0ULL) || (pgen == required_pot_gen);
    int want_loc = (have && pgen > 0ULL && pcm != 0ULL &&
                    g_wss.l1_pot_frame_active.valid &&
                    g_wss.l1_pot_frame_active.generation == pgen && match_ok) ? 1 : 0;
    int want_all = 0;
    MPI_Allreduce(&want_loc, &want_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!want_all) {
        if(pot_binding_enforced && required_pot_gen > 0ULL) {
            int sup_loc = (have && pgen > required_pot_gen) ? 1 : 0;
            int sup_all = 0;
            MPI_Allreduce(&sup_loc, &sup_all, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
            res.pot_gen_superseded = (sup_all != 0);
        }
        return false;
    }

    int acq_loc = ml_schema_dag::acquire_lease(g_wss.op_id[WS_OP_L1_POT], 0, pot_lease) ? 1 : 0;
    int acq_all = 0;
    MPI_Allreduce(&acq_loc, &acq_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!acq_all) {
        if(acq_loc) {(void)ml_schema_dag::release_lease(pot_lease, nullptr);}
        return false;
    }

    const int n_loc = (int)P_t0.size();
    std::vector<double> x0, y0, z0, vx0, vy0, vz0, ax0, ay0, az0;
    std::vector<double> ax_pm, ay_pm, az_pm;
    std::vector<double> ax_ng, ay_ng, az_ng;
    std::vector<uint8_t> hermite_elig;
    std::vector<int64_t> dti_arr;
    std::vector<uint8_t> sts_flag;
    std::vector<double> ax_com0, ay_com0, az_com0, com_vx0, com_vy0, com_vz0, comp_mfrac;
    std::vector<double> cdx0, cdy0, cdz0, cdvx0, cdvy0, cdvz0;
    int alloc_ok_loc = 1;
    try {
        x0.resize((size_t)n_loc); y0.resize((size_t)n_loc); z0.resize((size_t)n_loc);
        vx0.resize((size_t)n_loc); vy0.resize((size_t)n_loc); vz0.resize((size_t)n_loc);
        ax0.resize((size_t)n_loc); ay0.resize((size_t)n_loc); az0.resize((size_t)n_loc);
        ax_pm.assign((size_t)n_loc, 0.0); ay_pm.assign((size_t)n_loc, 0.0); az_pm.assign((size_t)n_loc, 0.0);
        ax_ng.assign((size_t)n_loc, 0.0); ay_ng.assign((size_t)n_loc, 0.0); az_ng.assign((size_t)n_loc, 0.0);
        hermite_elig.assign((size_t)n_loc, 0u);
        dti_arr.assign((size_t)n_loc, 0LL);
#if defined(SINGLE_STAR_TIMESTEPPING) && (SINGLE_STAR_TIMESTEPPING > 0)
        sts_flag.assign((size_t)n_loc, 0u);
        ax_com0.assign((size_t)n_loc, 0.0); ay_com0.assign((size_t)n_loc, 0.0); az_com0.assign((size_t)n_loc, 0.0);
        com_vx0.assign((size_t)n_loc, 0.0); com_vy0.assign((size_t)n_loc, 0.0); com_vz0.assign((size_t)n_loc, 0.0);
        comp_mfrac.assign((size_t)n_loc, 0.0);
        cdx0.assign((size_t)n_loc, 0.0);  cdy0.assign((size_t)n_loc, 0.0);  cdz0.assign((size_t)n_loc, 0.0);
        cdvx0.assign((size_t)n_loc, 0.0); cdvy0.assign((size_t)n_loc, 0.0); cdvz0.assign((size_t)n_loc, 0.0);
#endif
        res.x_t1.assign((size_t)n_loc, 0.0);     res.y_t1.assign((size_t)n_loc, 0.0);     res.z_t1.assign((size_t)n_loc, 0.0);
        res.v_pre_x.assign((size_t)n_loc, 0.0);  res.v_pre_y.assign((size_t)n_loc, 0.0);  res.v_pre_z.assign((size_t)n_loc, 0.0);
        res.v_roll_x.assign((size_t)n_loc, 0.0); res.v_roll_y.assign((size_t)n_loc, 0.0); res.v_roll_z.assign((size_t)n_loc, 0.0);
        res.a_grav_x.assign((size_t)n_loc, 0.0); res.a_grav_y.assign((size_t)n_loc, 0.0); res.a_grav_z.assign((size_t)n_loc, 0.0);
        res.dtk_excess.assign((size_t)n_loc, 0.0);
        res.dti_sub.assign((size_t)n_loc, 0);
#ifdef HERMITE_INTEGRATION
        res.jerk_x.assign((size_t)n_loc, 0.0);   res.jerk_y.assign((size_t)n_loc, 0.0);   res.jerk_z.assign((size_t)n_loc, 0.0);
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && (SINGLE_STAR_TIMESTEPPING > 0)
        res.com_grav_x.assign((size_t)n_loc, 0.0); res.com_grav_y.assign((size_t)n_loc, 0.0); res.com_grav_z.assign((size_t)n_loc, 0.0);
        res.comp_dx1.assign((size_t)n_loc, 0.0);   res.comp_dy1.assign((size_t)n_loc, 0.0);   res.comp_dz1.assign((size_t)n_loc, 0.0);
        res.comp_dvx1.assign((size_t)n_loc, 0.0);  res.comp_dvy1.assign((size_t)n_loc, 0.0);  res.comp_dvz1.assign((size_t)n_loc, 0.0);
#endif
    } catch(...) {
        alloc_ok_loc = 0;
    }
    int alloc_ok_all = 0;
    MPI_Allreduce(&alloc_ok_loc, &alloc_ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!alloc_ok_all) {
        (void)ml_schema_dag::release_lease(pot_lease, nullptr);
        res = WsNeuralPotResult{};
        return false;
    }

    int sr_ok_loc = 1;
    if(dti_in.size() != (size_t)n_loc) {sr_ok_loc = 0;}
#ifdef HERMITE_INTEGRATION
    if(herm_elig_in.size() != (size_t)n_loc) {sr_ok_loc = 0;}
#endif
    for(int a = 0; a < n_loc; ++a) {
        const particle_data &p = P_t0[(size_t)a];
        x0[(size_t)a]  = (double)p.Pos[0];
        y0[(size_t)a]  = (double)p.Pos[1];
        z0[(size_t)a]  = (double)p.Pos[2];
        vx0[(size_t)a] = (double)p.Vel[0];
        vy0[(size_t)a] = (double)p.Vel[1];
        vz0[(size_t)a] = (double)p.Vel[2];
        double ag_sr[3] = {0.0, 0.0, 0.0};
        const gas_cell_data *ca = (has_gas[(size_t)a] && (size_t)a < C_t0.size()) ? &C_t0[(size_t)a] : nullptr;
        if(!ws_extract_grav_sr_part(p, ca, ag_sr)) {sr_ok_loc = 0;}
        ax0[(size_t)a] = ag_sr[0];
        ay0[(size_t)a] = ag_sr[1];
        az0[(size_t)a] = ag_sr[2];
        if(ca != nullptr) {
            ax_ng[(size_t)a] += (double)ca->HydroAccel[0];
            ay_ng[(size_t)a] += (double)ca->HydroAccel[1];
            az_ng[(size_t)a] += (double)ca->HydroAccel[2];
#ifdef TURB_DRIVING
            ax_ng[(size_t)a] += (double)ca->TurbAccel[0];
            ay_ng[(size_t)a] += (double)ca->TurbAccel[1];
            az_ng[(size_t)a] += (double)ca->TurbAccel[2];
#endif
#ifdef RT_RAD_PRESSURE_OUTPUT
            ax_ng[(size_t)a] += (double)ca->Rad_Accel[0];
            ay_ng[(size_t)a] += (double)ca->Rad_Accel[1];
            az_ng[(size_t)a] += (double)ca->Rad_Accel[2];
#endif
        }
#ifdef PMGRID
        ax_pm[(size_t)a] = (double)p.GravPM[0];
        ay_pm[(size_t)a] = (double)p.GravPM[1];
        az_pm[(size_t)a] = (double)p.GravPM[2];
#endif
#ifdef HERMITE_INTEGRATION
        hermite_elig[(size_t)a] = ((size_t)a < herm_elig_in.size()) ? herm_elig_in[(size_t)a] : 0u;
#else
        (void)herm_elig_in;
#endif
        dti_arr[(size_t)a] = ((size_t)a < dti_in.size()) ? (int64_t)dti_in[(size_t)a] : 0LL;
#if defined(SINGLE_STAR_TIMESTEPPING) && (SINGLE_STAR_TIMESTEPPING > 0)
        sts_flag[(size_t)a] = (p.SuperTimestepFlag > 0) ? (uint8_t)std::min(255, (int)p.SuperTimestepFlag) : 0u;
        ax_com0[(size_t)a]  = (double)p.COM_GravAccel[0];
        ay_com0[(size_t)a]  = (double)p.COM_GravAccel[1];
        az_com0[(size_t)a]  = (double)p.COM_GravAccel[2];
        {
            const Vec3<double> cv = super_timestepped_sink_com_velocity(a, P_t0.data());
            com_vx0[(size_t)a] = cv[0];
            com_vy0[(size_t)a] = cv[1];
            com_vz0[(size_t)a] = cv[2];
        }
        {
            const double mt = (double)p.Mass + (double)p.comp_Mass;
            comp_mfrac[(size_t)a] = (mt > 0.0) ? ((double)p.comp_Mass / mt) : 0.0;
        }
        cdx0[(size_t)a]     = (double)p.comp_dx[0];
        cdy0[(size_t)a]     = (double)p.comp_dx[1];
        cdz0[(size_t)a]     = (double)p.comp_dx[2];
        cdvx0[(size_t)a]    = (double)p.comp_dv[0];
        cdvy0[(size_t)a]    = (double)p.comp_dv[1];
        cdvz0[(size_t)a]    = (double)p.comp_dv[2];
#endif
    }

    int sr_ok_all = 0;
    MPI_Allreduce(&sr_ok_loc, &sr_ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!sr_ok_all) {
        (void)ml_schema_dag::release_lease(pot_lease, nullptr);
        res = WsNeuralPotResult{};
        return false;
    }

    WsGravHookCtx hctx{};
    hctx.P_t0    = P_t0.empty() ? nullptr : P_t0.data();
    hctx.C_t0    = C_t0.empty() ? nullptr : C_t0.data();
    hctx.has_gas = has_gas.empty() ? nullptr : has_gas.data();
    hctx.n_loc   = n_loc;

    ml_neural_pot::RolloutConfig cfg{};
    cfg.ti_start   = (int64_t)t0;
    cfg.ti_end     = (int64_t)t1;
    cfg.dti_l1     = (int64_t)dti_l1;
    cfg.n_substeps = std::max(1, S_sub);
    cfg.BoxSize    = All.BoxSize;
#ifdef BOX_PERIODIC
    cfg.periodic   = true;
#endif
#ifdef PMGRID
    cfg.pm_synced_at_t0 = pm_kick_open;
    cfg.dtk_pm_open     = pm_kick_open ? dtk_pm_open : 0.0;
#else
    (void)pm_kick_open; (void)dtk_pm_open;
#endif
#ifdef BOX_SHEARING
    cfg.box_shearing       = true;
    cfg.shearing_phi_coord = BOX_SHEARING_PHI_COORDINATE;
    cfg.shearing_omega     = BOX_SHEARING_OMEGA_BOX_CENTER;
#endif
#ifdef HERMITE_INTEGRATION
    cfg.hermite_active     = true;
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && (SINGLE_STAR_TIMESTEPPING > 0)
    cfg.single_star_binary = true;
#endif
    /* Live co-moving Galilean |a|^2-weighted center x0_a2(t0) & drift velocity v0_a2(t0)
     * computed over the SAME dynamical reference cohort as training (dti_i < ref_dti_ceil,
     * independent of S or certification masks) so moving cusps/galaxies/clusters never pin
     * to a stationary lab-frame potential and preserve exact co-moving symplectic energy. */
    ml_neural_pot::NeuralPotFrame live_frame = g_wss.l1_pot_frame_active;
    live_frame.v0[0] = live_frame.v0[1] = live_frame.v0[2] = 0.0;
    if(live_frame.ref_dti_ceil > 0) {
        const double inv_a0_sq = (live_frame.a0 > 0.0 && std::isfinite(live_frame.a0))
                               ? (1.0 / (live_frame.a0 * live_frame.a0)) : 1.0;
        double a2_loc[15]{};
        const size_t n_ro = g_wss.l1_ro_idx.size();
        for(size_t a = 0; a < n_ro; ++a) {
            const int i = g_wss.l1_ro_idx[a];
            if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0)) {continue;}
#ifdef KETJU_REGULARIZATION
            if(P[i].KetjuIntegrated != 0) {continue;}
#endif
            const integertime dti_i = (a < g_wss.l1_ro_ti.size()) ? g_wss.l1_ro_ti[a] : 0;
            if(!(dti_i > 0) || (int64_t)dti_i >= live_frame.ref_dti_ceil) {continue;}
            const double m_i = (double)P[i].Mass;
            const double vx_i = (double)P[i].Vel[0];
            const double vy_i = (double)P[i].Vel[1];
            const double vz_i = (double)P[i].Vel[2];
            const double v2_i = vx_i * vx_i + vy_i * vy_i + vz_i * vz_i;
            a2_loc[8]  += m_i;
            a2_loc[9]  += m_i * vx_i;
            a2_loc[10] += m_i * vy_i;
            a2_loc[11] += m_i * vz_i;
            a2_loc[13] += m_i * v2_i;
            a2_loc[14] += m_i * m_i;
            double ag[3];
            const gas_cell_data *ci = (P[i].Type == 0 && CellP != nullptr && i < N_gas) ? &CellP[i] : nullptr;
            if(!ws_extract_grav_sr_part(P[i], ci, ag)) {continue;}
            const double wa2 = m_i * (ag[0] * ag[0] + ag[1] * ag[1] + ag[2] * ag[2]) * inv_a0_sq;
            if(!std::isfinite(wa2) || !(wa2 > 0.0)) {continue;}
            double dx = (double)P[i].Pos[0] - live_frame.x0[0];
            double dy = (double)P[i].Pos[1] - live_frame.x0[1];
            double dz = (double)P[i].Pos[2] - live_frame.x0[2];
            NEAREST_XYZ(dx, dy, dz, -1);
            a2_loc[0] += wa2 * dx; a2_loc[1] += wa2 * dy; a2_loc[2] += wa2 * dz;
            a2_loc[3] += wa2;
            a2_loc[4] += wa2 * vx_i;
            a2_loc[5] += wa2 * vy_i;
            a2_loc[6] += wa2 * vz_i;
            a2_loc[7] += wa2 * wa2;
            a2_loc[12] += wa2 * v2_i;
        }
        double a2_glob[15]{};
        MPI_Allreduce(a2_loc, a2_glob, 15, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        if(a2_glob[3] > 0.0 && std::isfinite(a2_glob[3])) {
            Vec3<MyDouble> x0_wrap{
                (MyDouble)(live_frame.x0[0] + a2_glob[0] / a2_glob[3]),
                (MyDouble)(live_frame.x0[1] + a2_glob[1] / a2_glob[3]),
                (MyDouble)(live_frame.x0[2] + a2_glob[2] / a2_glob[3])
            };
            (void)box_wrap_position_to_primary_image(x0_wrap);
            live_frame.x0[0] = (double)x0_wrap[0];
            live_frame.x0[1] = (double)x0_wrap[1];
            live_frame.x0[2] = (double)x0_wrap[2];
#if !defined(SELFGRAVITY_OFF) && !ML_ANALYTIC_GRAVITY_ACTIVE
            if(!cfg.box_shearing) {
                /* Enable co-moving frame drift v0 ONLY for self-gravitating cohorts where bulk
                 * motion is statistically resolved (>= 2*sigma_v0) AND its velocity standard error
                 * drifts by <= 0.15 * r0 over the window (preventing random frame walk on static cusps). */
                const double drift_win = std::fabs(ws_grav_hook_drift(&hctx, -1, t0, t1));
                auto try_v0_est = [&](double sw, double sw2, double svx, double svy, double svz, double sv2) -> bool {
                    if(!(sw > 0.0) || !(sw2 > 0.0) || !std::isfinite(sw) || !std::isfinite(sw2) || !std::isfinite(sv2)) {
                        return false;
                    }
                    const double sw_sq = sw * sw;
                    if(!std::isfinite(sw_sq) || sw_sq < 8.0 * sw2) {return false;}
                    const double neff = sw_sq / sw2;
                    const double vx_c = svx / sw, vy_c = svy / sw, vz_c = svz / sw;
                    const double v2_m = vx_c * vx_c + vy_c * vy_c + vz_c * vz_c;
                    const double var_v = std::max(0.0, (sv2 / sw) - v2_m);
                    const double sig_v0 = std::sqrt(var_v / neff);
                    const double v0_mag = std::sqrt(v2_m);
                    if(!std::isfinite(sig_v0) || !std::isfinite(v0_mag)) {return false;}
                    if(v0_mag < 2.0 * sig_v0) {return false;}
                    if(live_frame.r0 > 0.0 && sig_v0 * drift_win > 0.15 * live_frame.r0) {return false;}
                    live_frame.v0[0] = vx_c;
                    live_frame.v0[1] = vy_c;
                    live_frame.v0[2] = vz_c;
                    return true;
                };
                if(!try_v0_est(a2_glob[3], a2_glob[7], a2_glob[4], a2_glob[5], a2_glob[6], a2_glob[12])) {
                    (void)try_v0_est(a2_glob[8], a2_glob[14], a2_glob[9], a2_glob[10], a2_glob[11], a2_glob[13]);
                }
            }
#endif
        }
    }
    cfg.ood_pad_frac   = 0.10;
    cfg.max_da_t0_rms  = 0.08;
    cfg.max_rollout_ms = max_rollout_ms;
    cfg.frame          = live_frame;
    cfg.pot_lease     = &pot_lease;

    cfg.hooks.user_ctx                    = &hctx;
    cfg.hooks.eval_nongrav_gas_kick       = ws_grav_hook_nongrav_gas;
#if defined(SINGLE_STAR_TIMESTEPPING) && (SINGLE_STAR_TIMESTEPPING > 0)
    cfg.hooks.eval_binary_superstep       = ws_grav_hook_binary_superstep;
#endif
    cfg.hooks.eval_shearing_coriolis_boris = ws_grav_hook_boris;
    cfg.hooks.get_gravkick_factor         = ws_grav_hook_gravkick;
    cfg.hooks.get_drift_factor            = ws_grav_hook_drift;
    cfg.hooks.get_phys_dt                 = ws_grav_hook_phys_dt;

    ml_neural_pot::RolloutInput in{};
    in.n_loc   = n_loc;
    in.x0      = x0.empty() ? nullptr : x0.data();
    in.y0      = y0.empty() ? nullptr : y0.data();
    in.z0      = z0.empty() ? nullptr : z0.data();
    in.vx0     = vx0.empty() ? nullptr : vx0.data();
    in.vy0     = vy0.empty() ? nullptr : vy0.data();
    in.vz0     = vz0.empty() ? nullptr : vz0.data();
    in.ax0     = ax0.empty() ? nullptr : ax0.data();
    in.ay0     = ay0.empty() ? nullptr : ay0.data();
    in.az0     = az0.empty() ? nullptr : az0.data();
    in.ax_pm0       = ax_pm.empty() ? nullptr : ax_pm.data();
    in.ay_pm0       = ay_pm.empty() ? nullptr : ay_pm.data();
    in.az_pm0       = az_pm.empty() ? nullptr : az_pm.data();
    in.ax_ng0       = ax_ng.empty() ? nullptr : ax_ng.data();
    in.ay_ng0       = ay_ng.empty() ? nullptr : ay_ng.data();
    in.az_ng0       = az_ng.empty() ? nullptr : az_ng.data();
    in.hermite_elig = hermite_elig.empty() ? nullptr : hermite_elig.data();
    in.has_gas      = has_gas.empty() ? nullptr : has_gas.data();
    in.dti_i        = dti_arr.empty() ? nullptr : dti_arr.data();
#if defined(SINGLE_STAR_TIMESTEPPING) && (SINGLE_STAR_TIMESTEPPING > 0)
    in.super_timestep_flag = sts_flag.empty() ? nullptr : sts_flag.data();
    in.ax_com0   = ax_com0.empty() ? nullptr : ax_com0.data();
    in.ay_com0   = ay_com0.empty() ? nullptr : ay_com0.data();
    in.az_com0   = az_com0.empty() ? nullptr : az_com0.data();
    in.com_vx0   = com_vx0.empty() ? nullptr : com_vx0.data();
    in.com_vy0   = com_vy0.empty() ? nullptr : com_vy0.data();
    in.com_vz0   = com_vz0.empty() ? nullptr : com_vz0.data();
    in.comp_mass_frac = comp_mfrac.empty() ? nullptr : comp_mfrac.data();
    in.comp_dx0  = cdx0.empty() ? nullptr : cdx0.data();
    in.comp_dy0  = cdy0.empty() ? nullptr : cdy0.data();
    in.comp_dz0  = cdz0.empty() ? nullptr : cdz0.data();
    in.comp_dvx0 = cdvx0.empty() ? nullptr : cdvx0.data();
    in.comp_dvy0 = cdvy0.empty() ? nullptr : cdvy0.data();
    in.comp_dvz0 = cdvz0.empty() ? nullptr : cdvz0.data();
#endif

    ml_neural_pot::RolloutOutput out{};
    out.x_t1     = res.x_t1.empty() ? nullptr : res.x_t1.data();
    out.y_t1     = res.y_t1.empty() ? nullptr : res.y_t1.data();
    out.z_t1     = res.z_t1.empty() ? nullptr : res.z_t1.data();
    out.v_pre_x  = res.v_pre_x.empty() ? nullptr : res.v_pre_x.data();
    out.v_pre_y  = res.v_pre_y.empty() ? nullptr : res.v_pre_y.data();
    out.v_pre_z  = res.v_pre_z.empty() ? nullptr : res.v_pre_z.data();
    out.v_roll_x = res.v_roll_x.empty() ? nullptr : res.v_roll_x.data();
    out.v_roll_y = res.v_roll_y.empty() ? nullptr : res.v_roll_y.data();
    out.v_roll_z = res.v_roll_z.empty() ? nullptr : res.v_roll_z.data();
    out.a_grav_x   = res.a_grav_x.empty()   ? nullptr : res.a_grav_x.data();
    out.a_grav_y   = res.a_grav_y.empty()   ? nullptr : res.a_grav_y.data();
    out.a_grav_z   = res.a_grav_z.empty()   ? nullptr : res.a_grav_z.data();
    out.dtk_excess = res.dtk_excess.empty() ? nullptr : res.dtk_excess.data();
    out.dti_sub    = res.dti_sub.empty()    ? nullptr : res.dti_sub.data();
#ifdef HERMITE_INTEGRATION
    out.jerk_x   = res.jerk_x.empty() ? nullptr : res.jerk_x.data();
    out.jerk_y   = res.jerk_y.empty() ? nullptr : res.jerk_y.data();
    out.jerk_z   = res.jerk_z.empty() ? nullptr : res.jerk_z.data();
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && (SINGLE_STAR_TIMESTEPPING > 0)
    out.com_grav_x = res.com_grav_x.empty() ? nullptr : res.com_grav_x.data();
    out.com_grav_y = res.com_grav_y.empty() ? nullptr : res.com_grav_y.data();
    out.com_grav_z = res.com_grav_z.empty() ? nullptr : res.com_grav_z.data();
    out.comp_dx1   = res.comp_dx1.empty() ? nullptr : res.comp_dx1.data();
    out.comp_dy1   = res.comp_dy1.empty() ? nullptr : res.comp_dy1.data();
    out.comp_dz1   = res.comp_dz1.empty() ? nullptr : res.comp_dz1.data();
    out.comp_dvx1  = res.comp_dvx1.empty() ? nullptr : res.comp_dvx1.data();
    out.comp_dvy1  = res.comp_dvy1.empty() ? nullptr : res.comp_dvy1.data();
    out.comp_dvz1  = res.comp_dvz1.empty() ? nullptr : res.comp_dvz1.data();
#endif

    const bool ok = ml_neural_pot::execute_neural_pot_rollout_collective(cfg, in, out, res.diag, MPI_COMM_WORLD);
    (void)ml_schema_dag::release_lease(pot_lease, nullptr);

    g_wss.l1_npot_ood_rejects    += res.diag.ood_rejects;
    g_wss.l1_npot_nonfin_rejects += res.diag.nonfinite_rejects;
    g_wss.l1_npot_bdet_rejects   += res.diag.boris_det_rejects;
    if(res.diag.substep_unrepresentable) {
        g_wss.l1_npot_unrep_defers++;
        return false;
    }
    if(res.diag.da_t0_measured) {
        g_wss.l1_npot_da_t0_last = res.diag.da_t0_rms;
        if(res.diag.da_t0_rms > 0.03) {
            g_wss.l1_pot_retrain_needed = true;
        }
    }
    if(res.diag.budget_deferred) {
        g_wss.l1_npot_budget_defers++;
        return false;
    }
    if(!ok || res.diag.da_t0_rejected || res.diag.da_t0_rms > cfg.max_da_t0_rms) {
        g_wss.l1_pot_retrain_needed = true;
        uint64_t ood_glob = 0ULL;
        long long n_coh_loc = (long long)n_loc, n_coh_glob = 0;
        MPI_Allreduce(&res.diag.ood_rejects, &ood_glob, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&n_coh_loc, &n_coh_glob, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        if(ood_glob > 0ULL && n_coh_glob > g_wss.l1_pot_retrain_min_n) {
            g_wss.l1_pot_retrain_min_n = n_coh_glob;
            g_wss.l1_pot_retrain_wait_skips = 0;
        }
        return false;
    }
    res.used         = true;
    res.pot_gen_used = pgen;
    g_wss.l1_npot_wins++;
    return true;
#endif
}

/* Single authoritative sub-budget + combined capture-cost check shared by L1 substep capture
 * and full-step potential seeding: each sub-pathway tracks its own <= 0.15% of ex-IO (with
 * cold-boot allowance <= 0.15 s so one-off Step-1 full-box capture never starves initial L1
 * capture), while combined tot_cap_s stays strictly <= WS_CAP_COMBINED_FRAC of ex-IO after cold-boot. */
static inline bool ws_l1_cap_budget_allows(double sub_cap_s, double tot_cap_s, double exio_s,
                                           double est_slot_s, int n_active_l1_slots, int n_new,
                                           bool allow_cold_boot)
{
    const double res      = (double)(n_active_l1_slots + n_new) * est_slot_s;
    const double next_sub = sub_cap_s + res;
    if(allow_cold_boot && next_sub <= 0.15) {return true;}
    return (next_sub <= 0.0015 * exio_s) && ((tot_cap_s + res) <= WS_CAP_COMBINED_FRAC * exio_s);
}

static inline int ws_log10_n_bucket(long long n_act)
{
    const double v = (n_act > 1) ? log10((double)n_act) : 0.0;
    int b = (int)floor(v);
    if(b < 0) {b = 0;}
    if(b > 7) {b = 7;}
    return b;
}

static bool ws_l1_stratum_discard_gate_ok(int s_idx, uint64_t active_cl_mask, uint64_t active_gas_mask)
{
    long long loc[WS_N_CLASSES * WS_N_STRATA_L1 * 2]{};
    for(int st = 0; st < WS_N_CLASSES * WS_N_STRATA_L1; ++st) {
        loc[2 * st + 0] = g_wss.l1_preimage_ok[s_idx][st];
        loc[2 * st + 1] = g_wss.l1_preimage_dis[s_idx][st];
    }
    long long glob[WS_N_CLASSES * WS_N_STRATA_L1 * 2]{};
    MPI_Allreduce(loc, glob, WS_N_CLASSES * WS_N_STRATA_L1 * 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    const uint64_t masks[WS_N_CLASSES] = {active_cl_mask, active_gas_mask};
    for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
        for(int jb = 0; jb < WS_N_STRATA_L1; ++jb) {
            if((masks[cls] & (1ULL << jb)) == 0ULL) {continue;}
            const int st = cls * WS_N_STRATA_L1 + jb;
            const long long ok = glob[2 * st + 0];
            const long long dis = glob[2 * st + 1];
            const long long tot = ok + dis;
            if(tot <= 0 || (double)dis > 0.05 * (double)tot) {return false;}
        }
    }
    return true;
}

static void ws_l1_open_capture_slots(double dt_disp)
{
    const double t_start = MPI_Wtime();
    if(g_ml_whole_state_mode_param != 2 || g_wss.parity_failed) {return;}
    /* Allow pure-native L1 capture on initial pure-native steps, ladder unlock windows, AND during
     * L0 native-replay audits (pending_audit.active, where all ops are strictly native).
     * Block during active L0/L1 deploys or L1's own audit. */
    if(g_wss.macro_active || g_wss.l1_active || g_wss.l1_pending_audit.active) {return;}
    if(!g_wss.l1_ro_valid_this_step) {return;}

    /* L0-over-L1 priority on full steps: never open a new L1 capture slot at a full step when L0
     * already has a certified K>=2 model ready to deploy (prevents L1 capture from starving L0!). */
    if(Flag_FullStep == 1 && !g_wss.pending_audit.active) {
        bool l0_ready = false;
        for(int k = 1; k < WS_NK_ALL && !l0_ready; ++k) {
            const int sl = ws_op_slot_for_k(0, k);
            if(sl < 0) {continue;}
            for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
                if(g_wss.op_id[cls] < 0) {continue;}
                uint64_t pgen = 0, pcm = 0, ptok = 0;
                if(ml_schema_dag::get_slot_published_info(g_wss.op_id[cls], sl, pgen, pcm, ptok) &&
                   pgen > 0ULL && pcm != 0ULL &&
                   !(g_wss.audit_retired_gen[cls][k] != 0ULL && pgen <= g_wss.audit_retired_gen[cls][k])) {
                    l0_ready = true;
                    break;
                }
            }
        }
        if(l0_ready) {return;}
    }

    int b_hi = 0, b_dom = 0;
    integertime ti_next_coarse = TIMEBASE, ti_pm_nat = 0, ti_pm_ceil = TIMEBASE;
    bool pm_synced = false;
    long long n_act_glob = 0;
    long long glob_bin_cnt[TIMEBINS]{};
    if(!ws_l1_select_pivot_and_ceiling(dt_disp, b_hi, b_dom, ti_next_coarse,
                                       pm_synced, ti_pm_nat, ti_pm_ceil, n_act_glob,
                                       glob_bin_cnt)) {return;}
    if(n_act_glob < 1) {return;}

    const integertime t0 = All.Ti_Current;
    integertime ti_ceil = std::min(ti_next_coarse, ti_pm_ceil);
    if(ti_ceil > TIMEBASE) {ti_ceil = TIMEBASE;}
    if(All.Ti_nextoutput >= 0 && ti_ceil >= All.Ti_nextoutput) {
        ti_ceil = (All.Ti_nextoutput > t0) ? (All.Ti_nextoutput - 1) : t0;
    }
    const integertime span_max = (ti_ceil > t0) ? (ti_ceil - t0) : 0;
    if(span_max <= 0) {return;}

    const int exp_reg = ws_l1_expected_regime(n_act_glob);

    /* Synchronize pending DAG work across all ranks for all L1 regime ops (4..9). */
    int pending_loc[WS_N_OPS_L1 * WS_NL1]{}, pending_glob[WS_N_OPS_L1 * WS_NL1]{};
    for(int l1o = 0; l1o < WS_N_OPS_L1; ++l1o) {
        const int op = WS_N_OPS_L0 + l1o;
        if(g_wss.op_id[op] < 0) {continue;}
        for(int s = 0; s < WS_NL1; ++s) {
            pending_loc[l1o * WS_NL1 + s] = ml_schema_dag::slot_has_pending_work(g_wss.op_id[op], s) ? 1 : 0;
        }
    }
    MPI_Allreduce(pending_loc, pending_glob, WS_N_OPS_L1 * WS_NL1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    double snap_delta = (ThisTask == 0) ? (All.CPU_Sum[CPU_SNAPSHOT] - g_wss.cpu_snap_at_register) : 0.0;
    MPI_Bcast(&snap_delta, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    const double ml_tot_loc = g_wss.wall_ro_bins_s + g_wss.wall_prop_s + g_wss.wall_ckpt_s +
                              g_wss.wall_item1_s + g_wss.wall_restore_s + g_wss.wall_capture_s +
                              g_wss.wall_pm_track_s;
    const double exio_non_ml_loc = DMAX(0.0, (MPI_Wtime() - g_wss.t_register_wtime) - snap_delta - ml_tot_loc);
    const double steady_cap_loc = DMAX(0.0, g_wss.wall_capture_s - std::min(g_wss.wall_cap_boot_s, WS_CAP_BOOT_MAX_S));
    double cap_t_loc[3] = {g_wss.wall_l1_capture_s, exio_non_ml_loc, steady_cap_loc};
    double cap_t_glob[3]{};
    MPI_Allreduce(cap_t_loc, cap_t_glob, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    const double est_slot_cap_s = (g_wss.n_l1_cap_harvests_done > 0)
                                ? (cap_t_glob[0] / (double)g_wss.n_l1_cap_harvests_done) : 0.01;
    int n_active_l1_slots = 0;
    for(int s = 0; s < WS_NL1; ++s) {if(g_wss.l1_cap_slots[s].active) {n_active_l1_slots++;}}

    /* Check active classes present in ActiveParticleList. */
    int cls_present_loc[WS_N_CLASSES]{}, cls_present_glob[WS_N_CLASSES]{};
    const int n_act = (int)g_wss.l1_ro_idx.size();
    for(int a = 0; a < n_act; ++a) {
        const int i = g_wss.l1_ro_idx[(size_t)a];
        if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
        const int cls = (P[i].Type == 0 && CellP != nullptr && i < N_gas) ? 1 : 0;
        cls_present_loc[cls] = 1;
    }
    MPI_Allreduce(cls_present_loc, cls_present_glob, WS_N_CLASSES, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    /* Staged L1 ladder across S in {2, 4, 8, 16, 32}:
     * S=2,4 eligible immediately; S=8 after S=2||4; S=16 after S=8; S=32 after S=16. */
    bool s_cert[WS_NL1]{};
    for(int s = 0; s < WS_NL1; ++s) {
        for(int reg = 0; reg < WS_N_L1_REGIMES && !s_cert[s]; ++reg) {
            if(reg != exp_reg && reg != 0) {continue;}
            for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
                if(!cls_present_glob[cls]) {continue;}
                const int l1o = ws_l1_op_sub(reg, cls);
                const int op  = WS_N_OPS_L0 + l1o;
                uint64_t g0 = 0, cm0 = 0, tk0 = 0;
                if(g_wss.op_id[op] >= 0 &&
                   ml_schema_dag::get_slot_published_info(g_wss.op_id[op], s, g0, cm0, tk0) &&
                   g0 > 0ULL && cm0 != 0ULL && !ws_l1_slot_is_retired_sub(l1o, s, g0)) {
                    s_cert[s] = true;
                    break;
                }
            }
        }
    }

    bool want_open[WS_NL1]{};
    integertime open_dti_dom[WS_NL1]{};
    int open_b_dom[WS_NL1]{};
    bool any_open = false;
    int n_new = 0;
    for(int s = 0; s < WS_NL1; ++s) {
        if(g_wss.l1_cap_slots[s].active) {continue;}
        const int S = WS_L1_S_LIST[s];
        if(S == 8  && !s_cert[1] && !s_cert[0]) {continue;}
        if(S == 16 && !s_cert[2])               {continue;}
        if(S == 32 && !s_cert[3])               {continue;}
        const int b_dom_s = ws_l1_pick_eligible_bdom(b_hi, glob_bin_cnt, t0, span_max, S);
        if(b_dom_s <= 0) {continue;}
        const integertime dti_dom_s = GET_INTEGERTIME_FROM_TIMEBIN(b_dom_s);
        const integertime dti_l1 = (integertime)S * dti_dom_s;
        const integertime t1 = t0 + dti_l1;
        const bool ok_out = (All.Ti_nextoutput < 0 || t1 < All.Ti_nextoutput) && (t1 <= TIMEBASE);
        if(!ok_out || t1 > ti_next_coarse || t1 > ti_pm_ceil) {continue;}
        if(!ws_check_physical_step_bounds(t0, t1, dt_disp)) {continue;}

        bool need_any_cls = false;
        bool any_unpub_cls = false;
        bool any_ret_cls   = false;
        bool ret_backoff_reset = false;
        unsigned int ret_l1o_mask = 0u;
        for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
            if(!cls_present_glob[cls]) {continue;}
            const int l1o = ws_l1_op_sub(exp_reg, cls);
            const int op  = WS_N_OPS_L0 + l1o;
            if(g_wss.op_id[op] < 0 || pending_glob[l1o * WS_NL1 + s] != 0) {continue;}
            uint64_t pgen = 0, pcm = 0, ptok = 0;
            (void)ml_schema_dag::get_slot_published_info(g_wss.op_id[op], s, pgen, pcm, ptok);
            const bool ret = ws_l1_slot_is_retired_sub(l1o, s, pgen);
            if(ret) {
                any_ret_cls = true;
                if(g_wss.l1_audit_retired_gen[l1o][s] > g_wss.l1_cap_retire_retry_gen[l1o][s]) {
                    ret_backoff_reset = true;
                    ret_l1o_mask |= (1u << l1o);
                }
            }
            if(pgen == 0) {any_unpub_cls = true;}
            if(pgen == 0 || pcm == 0ULL || ret) {need_any_cls = true;}
        }
        if(!need_any_cls) {continue;}
        const int l1o0 = ws_l1_op_sub(exp_reg, 0);
        const int l1o1 = ws_l1_op_sub(exp_reg, 1);
        const long long l1_rows_tot = g_wss.l1_captured_rows_submitted[l1o0][s] +
                                      g_wss.l1_captured_rows_submitted[l1o1][s];
        const bool allow_cold_boot = !any_ret_cls && any_unpub_cls && (l1_rows_tot < 2048LL);
        const bool eff_cold_boot   = allow_cold_boot && !g_wss.l1_cap_suppressed_backoff[s];
        if(!eff_cold_boot && !ret_backoff_reset && g_wss.l1_substeps_seen < g_wss.l1_next_cap_substep[s]) {
            continue;
        }
        if(!ws_l1_cap_budget_allows(cap_t_glob[0], cap_t_glob[2], cap_t_glob[1],
                                    est_slot_cap_s, n_active_l1_slots, n_new + 1, eff_cold_boot)) {
            continue;
        }
        g_wss.l1_cap_open_attempts[s]++;
        for(int l1o = 0; l1o < WS_N_OPS_L1; ++l1o) {
            if((ret_l1o_mask & (1u << l1o)) != 0u) {
                g_wss.l1_cap_retire_retry_gen[l1o][s] = g_wss.l1_audit_retired_gen[l1o][s];
            }
        }
        want_open[s] = true;
        open_dti_dom[s] = dti_dom_s;
        open_b_dom[s]   = b_dom_s;
        any_open = true;
        n_new++;
    }
    /* Submit live (Pos, GravAccel) samples from the active L1 hierarchy ONLY when we do not
     * already hold a full-hierarchy (ro_dti_top) frame (preventing small-cohort substeps from
     * shrinking the full S=2..32 bounding envelope before the next full-step refresh). */
#if ML_ANY_GRAVITY_ACTIVE
    {
        const integertime full_dti_ref = (g_wss.l1_pot_full_dti_ceil > 0 &&
                                          g_wss.ro_top_bin <= g_wss.l1_pot_full_top_bin)
                                       ? g_wss.l1_pot_full_dti_ceil : g_wss.ro_dti_top;
        const bool defer_to_full_seed = (g_wss.l1_pot_frame_active.valid &&
                                         g_wss.l1_pot_frame_active_is_full &&
                                         full_dti_ref > 0 &&
                                         g_wss.l1_pot_frame_active.ref_dti_ceil >= (int64_t)full_dti_ref);
        const int b_pot_dom = (b_dom > 0) ? b_dom : b_hi;
        integertime pot_dti_ceil = (full_dti_ref > 0) ? full_dti_ref : 0;
        if(pot_dti_ceil <= 0 && b_pot_dom > 0) {
            const integertime dti_p = GET_INTEGERTIME_FROM_TIMEBIN(b_pot_dom);
            const integertime smax  = (integertime)WS_L1_S_LIST[WS_NL1 - 1];
            pot_dti_ceil = (dti_p <= TIMEBASE / smax) ? (smax * dti_p) : TIMEBASE;
        }
        if((!defer_to_full_seed || g_wss.l1_pot_retrain_needed) && pot_dti_ceil > 0) {
            std::vector<int> pot_idx;
            pot_idx.reserve((size_t)n_act);
            for(int a = 0; a < n_act; ++a) {
                const int i = g_wss.l1_ro_idx[(size_t)a];
                if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
#ifdef KETJU_REGULARIZATION
                if(P[i].KetjuIntegrated != 0) {continue;}
#endif
                const integertime dti_i = ((size_t)a < g_wss.l1_ro_ti.size()) ? g_wss.l1_ro_ti[(size_t)a] : 0;
                if(dti_i > 0 && dti_i < pot_dti_ceil) {pot_idx.push_back(i);}
            }
            ws_submit_live_neural_pot_samples(pot_idx, pot_dti_ceil);
        }
    }
#endif
    if(!any_open) {
        const double dt_c = MPI_Wtime() - t_start;
        g_wss.wall_capture_s    += dt_c;
        g_wss.wall_l1_capture_s += dt_c;
        return;
    }

    integertime dti_l1_max = 0;
    for(int s = 0; s < WS_NL1; ++s) {
        if(want_open[s]) {
            const integertime dl1 = (integertime)WS_L1_S_LIST[s] * open_dti_dom[s];
            if(dl1 > dti_l1_max) {dti_l1_max = dl1;}
        }
    }

    ws_ensure_global_kinematics();
    const size_t loc_quota = std::max<size_t>(64u, (size_t)(4096ULL / (uint64_t)std::max(1, NTask)));
    /* Filter strictly promoted candidates (dti_i < dti_l1_max) BEFORE striding so 100% of sampled
     * rows belong to >=2x jump strata instead of discarding ~85% unpromoted particles post-stride! */
    std::vector<int> elig_a;
    elig_a.reserve((size_t)n_act);
    for(int a = 0; a < n_act; ++a) {
        const int i = g_wss.l1_ro_idx[(size_t)a];
        if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
#ifdef KETJU_REGULARIZATION
        if(P[i].KetjuIntegrated != 0) {continue;}
#endif
        const integertime dti_i = g_wss.l1_ro_ti[(size_t)a];
        if(dti_i > 0 && dti_i < dti_l1_max) {elig_a.push_back(a);}
    }
    std::vector<int> cand_a;
    if(!elig_a.empty()) {
        const size_t n_elig = elig_a.size();
        const size_t stride = std::max<size_t>(1u, n_elig / loc_quota);
        cand_a.reserve(std::min(n_elig, loc_quota));
        for(size_t k = 0; k < n_elig && cand_a.size() < loc_quota; k += stride) {
            cand_a.push_back(elig_a[k]);
        }
    }

    std::vector<WsCaptureKey> loc_keys;
    loc_keys.reserve(cand_a.size());
    for(size_t ci = 0; ci < cand_a.size(); ++ci) {
        const int i = g_wss.l1_ro_idx[(size_t)cand_a[ci]];
        loc_keys.push_back({(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number,
                            (uint64_t)P[i].ID_generation, (int32_t)P[i].Type,
                            (int32_t)ThisTask, (int32_t)ci, 0});
    }
    const int nb_loc = (int)(loc_keys.size() * sizeof(WsCaptureKey));
    std::vector<int> rcnt(NTask, 0), rdisp(NTask, 0);
    MPI_Allgather(&nb_loc, 1, MPI_INT, rcnt.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int tot_b = 0;
    for(int r = 0; r < NTask; ++r) {rdisp[r] = tot_b; tot_b += rcnt[r];}
    if(tot_b <= 0) {
        const double dt_c = MPI_Wtime() - t_start;
        g_wss.wall_capture_s    += dt_c;
        g_wss.wall_l1_capture_s += dt_c;
        return;
    }
    std::vector<WsCaptureKey> all_cand_keys((size_t)tot_b / sizeof(WsCaptureKey));
    MPI_Allgatherv(loc_keys.empty() ? nullptr : loc_keys.data(), nb_loc, MPI_BYTE,
                   all_cand_keys.data(), rcnt.data(), rdisp.data(), MPI_BYTE, MPI_COMM_WORLD);
    std::vector<WsIdentKey> sorted_ids;
    sorted_ids.reserve(all_cand_keys.size());
    for(const auto &wk : all_cand_keys) {sorted_ids.push_back({wk.id, wk.child, wk.gen, wk.type, 0});}
    std::sort(sorted_ids.begin(), sorted_ids.end(), ws_ident_less);
    sorted_ids.erase(std::unique(sorted_ids.begin(), sorted_ids.end(), ws_ident_eq), sorted_ids.end());
    std::vector<int> gcnt_t0;
    ws_count_identities_active_global(sorted_ids, gcnt_t0, -1);

    std::vector<int> uniq_a;
    uniq_a.reserve(cand_a.size());
    for(size_t ci = 0; ci < cand_a.size(); ++ci) {
        const WsCaptureKey &wk = loc_keys[ci];
        const WsIdentKey q{wk.id, wk.child, wk.gen, wk.type, 0};
        auto it = std::lower_bound(sorted_ids.begin(), sorted_ids.end(), q, ws_ident_less);
        if(it != sorted_ids.end() && ws_ident_eq(*it, q) && gcnt_t0[(size_t)(it - sorted_ids.begin())] == 1) {
            uniq_a.push_back(cand_a[ci]);
        }
    }

    for(int s = 0; s < WS_NL1; ++s) {
        if(!want_open[s]) {continue;}
        WsWindowSlot &slot = g_wss.l1_cap_slots[s];
        const int S = WS_L1_S_LIST[s];
        const integertime dti_dom_s = open_dti_dom[s];
        const integertime dti_l1 = (integertime)S * dti_dom_s;
        const integertime t1 = t0 + dti_l1;
        int l1_bin_s = open_b_dom[s];
        for(int sh = S; sh > 1; sh >>= 1) {l1_bin_s++;}
        const integertime pm_step_open = (pm_synced && ti_pm_nat == dti_l1) ? ti_pm_nat : 0;
        double dtk_pm_open = 0.0;
#ifdef PMGRID
        if(pm_step_open > 0) {
            const integertime tmid = t0 + dti_l1 / 2;
            dtk_pm_open = get_gravkick_factor(t0, tmid, -1, 0);
        }
#endif
        /* Run pure Neural Potential KDK base rollout when published so gas L1 captures learn
         * the exact residual true(t1) - neural_pot_base(t1). */
        WsNeuralPotResult grav_res{};
        std::vector<int> snap_pos_of_a;
        bool use_grav_base = false;
        int  slot_reg = 0;
#if ML_ANY_GRAVITY_ACTIVE
        if(g_wss.l1_cap_t0_snap.valid && g_wss.l1_cap_t0_snap.t0 == t0) {
            const auto &sn = g_wss.l1_cap_t0_snap;
            std::vector<particle_data> cP;
            std::vector<gas_cell_data> cC;
            std::vector<uint8_t>       cG;
            std::vector<uint8_t>       cH;
            std::vector<integertime>   cDti;
            std::vector<int>           cBins;
            snap_pos_of_a.assign((size_t)n_act, -1);
            cP.reserve(sn.idx.size());
            cC.reserve(sn.idx.size());
            cG.reserve(sn.idx.size());
            cH.reserve(sn.idx.size());
            cDti.reserve(sn.idx.size());
            cBins.reserve(sn.idx.size());
            for(size_t a = 0; a < sn.idx.size() && a < (size_t)n_act; ++a) {
                if(sn.P_t0[a].Mass <= 0.0) {continue;}
#ifdef KETJU_REGULARIZATION
                if(sn.P_t0[a].KetjuIntegrated != 0) {continue;}
#endif
                const integertime dti_i = (g_wss.l1_ro_ti[a] > 0) ? g_wss.l1_ro_ti[a] : dti_dom_s;
                if(dti_i >= dti_l1) {continue;}
                snap_pos_of_a[a] = (int)cP.size();
                cP.push_back(sn.P_t0[a]);
                cC.push_back(sn.C_t0[a]);
                cG.push_back(sn.has_gas[a]);
                cH.push_back((a < sn.hermite_elig.size()) ? sn.hermite_elig[a] : 0u);
                cDti.push_back(dti_i);
                cBins.push_back(sn.bins[a]);
            }
            const double cap_budget_s = std::max(0.15, 0.0015 * cap_t_glob[1]);
            const double cap_rem_s    = std::max(0.01, cap_budget_s - cap_t_glob[0]);
            const double cap_rollout_ms = 0.50 * cap_rem_s * 1000.0;
            if(ws_run_neural_pot_rollout_collective(
                   cP, cC, cG, cH, cDti,
                   t0, t1, dti_l1, S, (pm_step_open > 0), dtk_pm_open,
                   g_wss.l1_pot_binding_set[s], g_wss.l1_pot_gen_bound[s], cap_rollout_ms, grav_res)) {
                slot_reg = 2;
                use_grav_base = true;
                if(!g_wss.l1_pot_binding_set[s]) {
                    ws_l1_bind_pot_context(s, grav_res.pot_gen_used, false);
                }
            } else if(grav_res.pot_gen_superseded) {
                ws_l1_bind_pot_context(s, 0ULL, true);
            }
        }
#endif
        /* Avoid redundant slot_reg=0 (macro-base) re-capture and retraining when exp_reg==2
         * fell back due to neural-potential rollout rejection while slot_reg=0 already certifies
         * every promoted stratum present in this window. */
        if(exp_reg == 2 && !use_grav_base) {
            uint64_t req_loc[WS_N_CLASSES]{}, req_glob[WS_N_CLASSES]{};
            for(int a : uniq_a) {
                const int i = g_wss.l1_ro_idx[(size_t)a];
                if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
                const integertime dti_i = (g_wss.l1_ro_ti[(size_t)a] > 0) ? g_wss.l1_ro_ti[(size_t)a] : dti_dom_s;
                if(dti_i >= dti_l1) {continue;}
                const int cls = (P[i].Type == 0 && CellP != nullptr && i < N_gas) ? 1 : 0;
                const int jb  = ws_l1_local_stratum(dti_l1, dti_i);
                if(jb >= 0 && jb < WS_N_STRATA_L1) {req_loc[cls] |= (1ULL << jb);}
            }
            MPI_Allreduce(req_loc, req_glob, WS_N_CLASSES, MPI_UNSIGNED_LONG_LONG, MPI_BOR, MPI_COMM_WORLD);
            bool reg0_all_pub = true;
            for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
                if(req_glob[cls] == 0ULL) {continue;}
                const int l1o0 = ws_l1_op_sub(0, cls);
                const int op0  = WS_N_OPS_L0 + l1o0;
                uint64_t pgen0 = 0, pcm0 = 0, ptok0 = 0;
                if(g_wss.op_id[op0] < 0 ||
                   !ml_schema_dag::get_slot_published_info(g_wss.op_id[op0], s, pgen0, pcm0, ptok0) ||
                   pgen0 == 0ULL || ((pcm0 & req_glob[cls]) != req_glob[cls]) ||
                   ws_l1_slot_is_retired_sub(l1o0, s, pgen0)) {
                    reg0_all_pub = false;
                    break;
                }
            }
            int reg0_pub_loc = reg0_all_pub ? 1 : 0, reg0_pub_all = 0;
            MPI_Allreduce(&reg0_pub_loc, &reg0_pub_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(reg0_pub_all) {
                g_wss.l1_cap_suppressed_backoff[s] = true;
                g_wss.l1_cap_backoff_gap[s]  = std::min(32, std::max(1, g_wss.l1_cap_backoff_gap[s] * 2));
                g_wss.l1_next_cap_substep[s] = g_wss.l1_substeps_seen + (long long)g_wss.l1_cap_backoff_gap[s];
                continue;
            }
        }
        g_wss.l1_cap_suppressed_backoff[s] = false;
        slot.rows.clear();
        slot.rows.reserve(uniq_a.size());
        const WsKinScales ks_cap1 = ws_pack_kin_scales();
        for(int a : uniq_a) {
            const int i = g_wss.l1_ro_idx[(size_t)a];
            const integertime dti_i = (g_wss.l1_ro_ti[(size_t)a] > 0) ? g_wss.l1_ro_ti[(size_t)a] : dti_dom_s;
            /* Only capture strictly promoted particles (dti_i < dti_l1, jump factor >= 2x). */
            if(dti_i >= dti_l1) {continue;}
            const int is_gas = (P[i].Type == 0 && CellP != nullptr && i < N_gas) ? 1 : 0;
            const int jb = ws_l1_local_stratum(dti_l1, dti_i);
            WsCapturedT0 rec{};
            rec.key = {(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number,
                       (uint64_t)P[i].ID_generation, (int32_t)P[i].Type,
                       (int32_t)ThisTask, (int32_t)slot.rows.size(), 0};
            rec.stratum  = is_gas * WS_N_STRATA_L1 + jb;
            rec.has_cell = is_gas;
            if(!ws_extract_features(i, P, CellP, dti_l1, dti_i,
                                    ks_cap1,
                                    rec.x_in, rec.basis)) {continue;}
            const int gp = (use_grav_base && (size_t)a < snap_pos_of_a.size()) ? snap_pos_of_a[(size_t)a] : -1;
            if(gp >= 0 && (size_t)gp < grav_res.x_t1.size()) {
                rec.x_base[0] = grav_res.x_t1[(size_t)gp];
                rec.x_base[1] = grav_res.y_t1[(size_t)gp];
                rec.x_base[2] = grav_res.z_t1[(size_t)gp];
                rec.v_base[0] = grav_res.v_pre_x[(size_t)gp];
                rec.v_base[1] = grav_res.v_pre_y[(size_t)gp];
                rec.v_base[2] = grav_res.v_pre_z[(size_t)gp];
                if(!is_gas && ws_symp_close_eligible(P[i]) &&
                   (size_t)gp < grav_res.a_grav_x.size() && (size_t)gp < grav_res.dtk_excess.size()) {
                    rec.a_roll[0]  = grav_res.a_grav_x[(size_t)gp];
                    rec.a_roll[1]  = grav_res.a_grav_y[(size_t)gp];
                    rec.a_roll[2]  = grav_res.a_grav_z[(size_t)gp];
                    rec.dtk_excess = grav_res.dtk_excess[(size_t)gp];
                    rec.dti_sub    = ((size_t)gp < grav_res.dti_sub.size()) ? (integertime)grav_res.dti_sub[(size_t)gp] : 0;
                }
            } else {
                for(int d = 0; d < 3; ++d) {
                    rec.x_base[d] = (double)P[i].Pos[d];
                    rec.v_base[d] = (double)P[i].Vel[d];
                }
            }
            rec.u_base = is_gas ? (double)CellP[i].InternalEnergy : 1.0;
#ifdef MAGNETIC
            for(int d = 0; d < 3; ++d) {rec.B_base[d] = is_gas ? (double)CellP[i].B[d] : 0.0;}
#endif
            slot.rows.push_back(rec);
        }
        std::vector<WsCaptureKey> final_loc_keys;
        final_loc_keys.reserve(slot.rows.size());
        for(const auto &r : slot.rows) {final_loc_keys.push_back(r.key);}
        const int fn_b = (int)(final_loc_keys.size() * sizeof(WsCaptureKey));
        MPI_Allgather(&fn_b, 1, MPI_INT, rcnt.data(), 1, MPI_INT, MPI_COMM_WORLD);
        tot_b = 0;
        for(int r = 0; r < NTask; ++r) {rdisp[r] = tot_b; tot_b += rcnt[r];}
        if(tot_b <= 0) {
            slot.rows.clear();
            slot.global_keys.clear();
            continue;
        }
        slot.global_keys.resize((size_t)tot_b / sizeof(WsCaptureKey));
        MPI_Allgatherv(final_loc_keys.empty() ? nullptr : final_loc_keys.data(), fn_b, MPI_BYTE,
                       slot.global_keys.data(), rcnt.data(), rdisp.data(), MPI_BYTE, MPI_COMM_WORLD);
        slot.active            = true;
        slot.k_idx             = s;
        slot.K                 = S;
        slot.t0                = t0;
        slot.t1                = t1;
        slot.dti_top           = dti_dom_s;
        slot.ti_pm_nat         = ti_pm_nat;
        slot.pm_step_t0        = pm_step_open;
        slot.pm_expected_at_t1 = (pm_step_open > 0) ? 1 : 0;
        slot.open_deploy_epoch = g_wss.deploy_audit_epoch;
        slot.l1_regime         = slot_reg;
        slot.l1_pot_gen        = grav_res.pot_gen_used;
    }
    g_wss.l1_cap_t0_snap.clear();
    ws_sync_coexistence_overrides();
    const double dt_c = MPI_Wtime() - t_start;
    g_wss.wall_capture_s    += dt_c;
    g_wss.wall_l1_capture_s += dt_c;
}

static void ws_l1_harvest_due_capture_slots(void)
{
    const double t_start = MPI_Wtime();
    const integertime now = All.Ti_Current;
    for(int s = 0; s < WS_NL1; ++s) {
        WsWindowSlot &slot = g_wss.l1_cap_slots[s];
        if(!slot.active) {continue;}
        if(now < slot.t1) {continue;}
        g_wss.n_cap_harvests_done++;
        g_wss.n_l1_cap_harvests_done++;

        /* Strict exact-time & purity validation: discard immediately if now > slot.t1 or contaminated. */
        bool valid_win = (now == slot.t1 && slot.open_deploy_epoch == g_wss.deploy_audit_epoch);
#ifdef PMGRID
        if(slot.pm_expected_at_t1 && All.PM_Ti_endstep != slot.t1) {valid_win = false;}
#endif
        int valid_loc = valid_win ? 1 : 0;
        int valid_glob = 0;
        MPI_Allreduce(&valid_loc, &valid_glob, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!valid_glob) {
            g_wss.l1_cap_backoff_gap[s] = std::min(32, std::max(1, g_wss.l1_cap_backoff_gap[s] * 2));
            g_wss.l1_next_cap_substep[s] = g_wss.l1_substeps_seen + (long long)g_wss.l1_cap_backoff_gap[s];
            slot.active = false;
            slot.rows.clear();
            slot.global_keys.clear();
            continue;
        }

        std::vector<WsIdentKey> sorted_ids;
        sorted_ids.reserve(slot.global_keys.size());
        for(const auto &wk : slot.global_keys) {sorted_ids.push_back({wk.id, wk.child, wk.gen, wk.type, 0});}
        std::sort(sorted_ids.begin(), sorted_ids.end(), ws_ident_less);
        sorted_ids.erase(std::unique(sorted_ids.begin(), sorted_ids.end(), ws_ident_eq), sorted_ids.end());
        /* Strictly O(N_sub): count ONLY synchronized active particles with P[i].Ti_current == slot.t1! */
        std::vector<int> gcnt_t1;
        ws_count_identities_active_global(sorted_ids, gcnt_t1, slot.t1);

        std::vector<int> id_to_gk(sorted_ids.size(), -1);
        for(size_t gk = 0; gk < slot.global_keys.size(); ++gk) {
            const WsIdentKey q{slot.global_keys[gk].id, slot.global_keys[gk].child,
                               slot.global_keys[gk].gen, slot.global_keys[gk].type, 0};
            auto it = std::lower_bound(sorted_ids.begin(), sorted_ids.end(), q, ws_ident_less);
            if(it != sorted_ids.end() && ws_ident_eq(*it, q)) {
                id_to_gk[(size_t)(it - sorted_ids.begin())] = (int)gk;
            }
        }

        std::vector<std::vector<WsEndpointRow>> send_buckets((size_t)NTask);
        const int n_act = (int)ActiveParticleList.size();
        if(!sorted_ids.empty() && n_act > 0) {
            WsIdentBloom bloom{};
            for(const auto &sk : sorted_ids) {bloom.insert(sk);}
            for(int a = 0; a < n_act; ++a) {
                const int i = ActiveParticleList[(size_t)a];
                if(i < 0 || i >= NumPart || P[i].Mass <= 0.0 || P[i].Ti_current != slot.t1) {continue;}
                const WsIdentKey q{(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number,
                                   (uint64_t)P[i].ID_generation, (int32_t)P[i].Type, 0};
                if(!bloom.maybe_contains(q)) {continue;}
                auto it = std::lower_bound(sorted_ids.begin(), sorted_ids.end(), q, ws_ident_less);
                if(it == sorted_ids.end() || !ws_ident_eq(*it, q)) {continue;}
                const size_t sid = (size_t)(it - sorted_ids.begin());
                if(gcnt_t1[sid] != 1) {continue;}
                const int gki = id_to_gk[sid];
                if(gki < 0) {continue;}
                const WsCaptureKey &wk = slot.global_keys[(size_t)gki];
                if(wk.origin_rank < 0 || wk.origin_rank >= NTask) {continue;}
                WsEndpointRow er{};
                er.origin_slot = wk.origin_slot;
                er.has_cell    = (P[i].Type == 0 && CellP != nullptr && i < N_gas) ? 1 : 0;
                er.p_end       = P[i];
                if(er.has_cell) {er.c_end = CellP[i];}
                send_buckets[(size_t)wk.origin_rank].push_back(er);
            }
        }

        std::vector<int> scnt(NTask, 0), rcnt(NTask, 0), sdisp(NTask, 0), rdisp(NTask, 0);
        int tot_s = 0;
        for(int r = 0; r < NTask; ++r) {
            scnt[r] = (int)(send_buckets[(size_t)r].size() * sizeof(WsEndpointRow));
            sdisp[r] = tot_s;
            tot_s += scnt[r];
        }
        MPI_Alltoall(scnt.data(), 1, MPI_INT, rcnt.data(), 1, MPI_INT, MPI_COMM_WORLD);
        int tot_r = 0;
        for(int r = 0; r < NTask; ++r) {rdisp[r] = tot_r; tot_r += rcnt[r];}

        std::vector<WsEndpointRow> send_flat((size_t)tot_s / sizeof(WsEndpointRow));
        size_t pos = 0;
        for(int r = 0; r < NTask; ++r) {
            for(const auto &er : send_buckets[(size_t)r]) {send_flat[pos++] = er;}
        }
        std::vector<std::vector<WsEndpointRow>>().swap(send_buckets);
        std::vector<WsEndpointRow> recv_flat((size_t)tot_r / sizeof(WsEndpointRow));
        MPI_Alltoallv(send_flat.empty() ? nullptr : send_flat.data(), scnt.data(), sdisp.data(), MPI_BYTE,
                      recv_flat.empty() ? nullptr : recv_flat.data(), rcnt.data(), rdisp.data(), MPI_BYTE,
                      MPI_COMM_WORLD);
        std::vector<WsEndpointRow>().swap(send_flat);

        /* Track explicit structural discards for captured rows not matched as synchronized active at t1. */
        std::vector<uint8_t> matched_row(slot.rows.size(), 0u);
        const size_t n_recv = recv_flat.size();
        std::vector<uint8_t> row_ok(n_recv, 0u);
        std::vector<double>  row_y(n_recv * WS_OUT_DIM, 0.0);
        integertime ti_pm_close = 0;
#ifdef PMGRID
        /* Any L1 window ending on a live PM closing boundary receives GIZMO's full closing PM kick
         * regardless of whether PM was synced at L1's sub-step start t0 (slot.pm_step_t0 == 0). */
        if(All.PM_Ti_endstep == slot.t1 && All.PM_Ti_endstep > All.PM_Ti_begstep) {
            ti_pm_close = All.PM_Ti_endstep - All.PM_Ti_begstep;
        }
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n_recv >= 256)
#endif
        for(size_t idx = 0; idx < n_recv; ++idx) {
            const WsEndpointRow &er = recv_flat[idx];
            if(er.origin_slot < 0 || (size_t)er.origin_slot >= slot.rows.size()) {continue;}
            const WsCapturedT0 &t0r = slot.rows[(size_t)er.origin_slot];
            if(ws_solve_forward_preimage(t0r, er, slot.t0, slot.t1, ti_pm_close, &row_y[idx * WS_OUT_DIM])) {
                row_ok[idx] = 1u;
            }
        }

        const int dout_cls[WS_N_CLASSES] = {WS_OUT_DIM_CL, WS_OUT_DIM_GAS};
        std::vector<double> vals_cls[WS_N_CLASSES];
        std::vector<ml_schema_dag::SampleRowMeta> metas_cls[WS_N_CLASSES];
        double l1_diag_loc[WS_N_CLASSES * WS_N_STRATA_L1 * 4]{};
        for(size_t idx = 0; idx < n_recv; ++idx) {
            const WsEndpointRow &er = recv_flat[idx];
            if(er.origin_slot < 0 || (size_t)er.origin_slot >= slot.rows.size()) {continue;}
            matched_row[(size_t)er.origin_slot] = 1u;
            const WsCapturedT0 &t0r = slot.rows[(size_t)er.origin_slot];
            const int st = std::max(0, std::min(WS_N_CLASSES * WS_N_STRATA_L1 - 1, (int)t0r.stratum));
            if(!row_ok[idx]) {
                g_wss.l1_preimage_dis[s][st]++;
                continue;
            }
            g_wss.l1_preimage_ok[s][st]++;
            const int cls = st / WS_N_STRATA_L1;
            const int jb  = st % WS_N_STRATA_L1;
            const int d_out = dout_cls[cls];
            const double *yp = &row_y[idx * WS_OUT_DIM];
            if(!g_wss.l1_tgt_diag_printed[s]) {
                double dx2 = 0.0, dv2 = 0.0;
                for(int m = 0; m < WS_NVEC; ++m) {
                    dx2 += yp[m] * yp[m];
                    dv2 += yp[WS_NVEC + m] * yp[WS_NVEC + m];
                }
                const double dxi2 = (cls == 1) ? (yp[2 * WS_NVEC] * yp[2 * WS_NVEC]) : 0.0;
                l1_diag_loc[st * 4 + 0] += 1.0;
                l1_diag_loc[st * 4 + 1] += dx2 / (double)WS_NVEC;
                l1_diag_loc[st * 4 + 2] += dv2 / (double)WS_NVEC;
                l1_diag_loc[st * 4 + 3] += dxi2;
            }
            for(int d = 0; d < WS_IN_DIM; ++d) {vals_cls[cls].push_back(t0r.x_in[d]);}
            for(int c = 0; c < d_out; ++c)     {vals_cls[cls].push_back(ws_asinh_encode(yp[c]));}
            vals_cls[cls].push_back(1.0);
            ml_schema_dag::SampleRowMeta m{};
            m.observation = {1ULL, (uint64_t)ThisTask, g_wss.obs_seq++};
            m.group       = {1ULL, 1ULL, 0ULL, (uint64_t)t0r.key.id ^ ((uint64_t)t0r.key.child * 0x9e3779b97f4a7c15ULL)};
            m.route       = (uint64_t)jb;
            m.ti_begin    = (uint64_t)slot.t0;
            m.dti         = std::max<uint64_t>(1ULL, (uint64_t)(slot.t1 - slot.t0));
            m.weight      = 1.0;
            m.flags       = ml_freeze::Eligible;
            metas_cls[cls].push_back(m);
        }
        /* Count coarsened/inactive/unmatched captured rows as explicit structural discards! */
        for(size_t ri = 0; ri < slot.rows.size(); ++ri) {
            if(!matched_row[ri]) {
                const int st = std::max(0, std::min(WS_N_CLASSES * WS_N_STRATA_L1 - 1, (int)slot.rows[ri].stratum));
                g_wss.l1_preimage_dis[s][st]++;
            }
        }
        if(!g_wss.l1_tgt_diag_printed[s]) {
            double l1_diag_glob[WS_N_CLASSES * WS_N_STRATA_L1 * 4]{};
            MPI_Allreduce(l1_diag_loc, l1_diag_glob, WS_N_CLASSES * WS_N_STRATA_L1 * 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            double n_any = 0.0;
            for(int st = 0; st < WS_N_CLASSES * WS_N_STRATA_L1; ++st) {n_any += l1_diag_glob[st * 4 + 0];}
            if(n_any >= 1.0) {
                g_wss.l1_tgt_diag_printed[s] = true;
                if(ThisTask == 0) {
                    printf("[ML_WS_STEP] first_l1_harvest_tgt_rms S=%d:", WS_L1_S_LIST[s]);
                    for(int st = 0; st < WS_N_CLASSES * WS_N_STRATA_L1; ++st) {
                        const double n_st = l1_diag_glob[st * 4 + 0];
                        if(n_st < 1.0) {continue;}
                        const double rdx = sqrt(l1_diag_glob[st * 4 + 1] / n_st);
                        const double rdv = sqrt(l1_diag_glob[st * 4 + 2] / n_st);
                        const double rxi = sqrt(l1_diag_glob[st * 4 + 3] / n_st);
                        printf(" %s%d(n=%.0f,dx=%.3g,dv=%.3g%s%.3g)",
                               (st >= WS_N_STRATA_L1) ? "g" : "c", st % WS_N_STRATA_L1,
                               n_st, rdx, rdv, (st >= WS_N_STRATA_L1) ? ",xi=" : ",z=", rxi);
                    }
                    printf("\n");
                    fflush(stdout);
                }
            }
        }

        long long n_sub_loc[WS_N_CLASSES]{}, n_sub_glob[WS_N_CLASSES]{};
        for(int cls = 0; cls < WS_N_CLASSES; ++cls) {n_sub_loc[cls] = (long long)metas_cls[cls].size();}
        MPI_Allreduce(n_sub_loc, n_sub_glob, WS_N_CLASSES, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        const int sreg = (slot.l1_regime >= 0 && slot.l1_regime < WS_N_L1_REGIMES) ? slot.l1_regime : 0;
        const long long freeze_min_rows = (sreg == 1) ? 256LL : 1024LL;
        if((n_sub_glob[0] + n_sub_glob[1]) > 0 && g_ml_whole_state_mode_param == 2) {
            long long dc = 0, rr = 0;
            ghost_exchange_topology_stamp(&dc, &rr);
            const uint64_t topo = ml_engine_pack_topology_epoch(dc, rr);
            g_wss.l1_captured_windows[s]++;
            for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
                const int l1o = ws_l1_op_sub(sreg, cls);
                const int op  = WS_N_OPS_L0 + l1o;
                if(g_wss.op_id[op] < 0) {continue;}
                if(n_sub_loc[cls] > 0) {
                    (void)ml_schema_dag::submit_samples(g_wss.op_id[op], s, vals_cls[cls].data(), false,
                                                        metas_cls[cls].data(), (uint64_t)n_sub_loc[cls],
                                                        (uint64_t)std::max(1, (int)ActiveParticleList.size()),
                                                        topo, nullptr);
                }
                g_wss.l1_captured_rows_submitted[l1o][s] += n_sub_glob[cls];
                if((g_wss.l1_captured_rows_submitted[l1o][s] - g_wss.l1_last_freeze_rows[l1o][s]) >= freeze_min_rows &&
                   !ml_schema_dag::slot_has_pending_work(g_wss.op_id[op], s)) {
                    if(ml_schema_dag::trigger_freeze_attempt(g_wss.op_id[op], s, 512, topo, false, 0ULL)) {
                        g_wss.l1_last_freeze_rows[l1o][s] = g_wss.l1_captured_rows_submitted[l1o][s];
                    }
                }
            }
            g_wss.l1_cap_backoff_gap[s] = std::min(32, std::max(1, g_wss.l1_cap_backoff_gap[s] * 2));
            g_wss.l1_next_cap_substep[s] = g_wss.l1_substeps_seen + (long long)g_wss.l1_cap_backoff_gap[s];
        }
        slot.active = false;
        slot.rows.clear();
        slot.global_keys.clear();
    }
    ws_sync_coexistence_overrides();
    const double dt_h = MPI_Wtime() - t_start;
    g_wss.wall_capture_s    += dt_h;
    g_wss.wall_l1_capture_s += dt_h;
}

static bool ws_l1_eval_residuals_pre_move(int s_idx, int &io_regime, int l1_bin,
                                          integertime dti_l1, integertime dti_dom,
                                          uint64_t cert_cl, uint64_t cert_gas,
                                          bool pm_synced, integertime ti_pm_nat,
                                          const WsModeBStage *hermite_snap = nullptr,
                                          bool *out_no_backoff = nullptr)
{
    const double t0 = MPI_Wtime();
    const bool from_snap = (hermite_snap != nullptr);
    const int n_act = (int)g_wss.l1_ro_idx.size();
    if(!from_snap) {
        g_wss.l1_active_idx.clear();
        g_wss.l1_own_state.clear();
        g_wss.l1_stratum_of.clear();
    }
    g_wss.l1_y_res.clear();
    g_wss.l1_grav_used = false;
    g_wss.l1_grav_a_roll.clear();
    g_wss.l1_grav_dtk_excess.clear();
    g_wss.l1_grav_dti_sub.clear();
    g_wss.l1_grav_jerk_roll.clear();
    g_wss.l1_grav_com_roll.clear();
    g_wss.l1_grav_comp_dx_roll.clear();
    g_wss.l1_grav_comp_dv_roll.clear();

    const uint64_t cert_cls[WS_N_CLASSES] = {cert_cl, cert_gas};
    std::vector<int> cls_pos[WS_N_CLASSES];
    int all_prom_loc = 1;
    long long n_prom_loc = 0;

    std::vector<integertime> pos_dti;
    std::vector<int>         pos_bins;
    int pre_alloc_ok = 1;
    try {
        if(!from_snap) {
            g_wss.l1_active_idx.reserve((size_t)n_act);
            g_wss.l1_own_state.reserve((size_t)n_act);
            g_wss.l1_stratum_of.reserve((size_t)n_act);
            pos_dti.reserve((size_t)n_act);
            pos_bins.reserve((size_t)n_act);
            for(int a = 0; a < n_act; ++a) {
                const int i = g_wss.l1_ro_idx[(size_t)a];
                if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
                /* Exclude any L0-owned particle (active OR retired!) to guarantee strict disjointness. */
                if(g_wss.macro_active && (size_t)i < g_wss.promoted_mask.size() &&
                   g_wss.promoted_mask[(size_t)i] != WS_OWN_NONE) {
                    all_prom_loc = 0;
                    continue;
                }
#ifdef KETJU_REGULARIZATION
                if(P[i].KetjuIntegrated != 0) {all_prom_loc = 0; continue;}
#endif
                const integertime dti_i = (g_wss.l1_ro_ti[(size_t)a] > 0) ? g_wss.l1_ro_ti[(size_t)a] : dti_dom;
                if(dti_i >= dti_l1) {all_prom_loc = 0; continue;}
                const int cls = (P[i].Type == 0 && CellP != nullptr && i < N_gas) ? 1 : 0;
                const int jb  = ws_l1_local_stratum(dti_l1, dti_i);
                if((cert_cls[cls] & (1ULL << jb)) != 0ULL) {
                    const int pos = (int)g_wss.l1_active_idx.size();
                    g_wss.l1_active_idx.push_back(i);
                    g_wss.l1_own_state.push_back(WS_OWN_ACTIVE);
                    g_wss.l1_stratum_of.push_back((int8_t)jb);
                    pos_dti.push_back(dti_i);
                    pos_bins.push_back((a < (int)g_wss.l1_ro_bins.size()) ? g_wss.l1_ro_bins[(size_t)a] : (int)P[i].TimeBin);
                    cls_pos[cls].push_back(pos);
                    n_prom_loc++;
                } else {
                    all_prom_loc = 0;
                }
            }
        } else {
            const size_t nc = g_wss.l1_active_idx.size();
            pos_dti  = hermite_snap->cohort_dti;
            pos_bins = hermite_snap->cohort_ro_bins;
            for(size_t a = 0; a < nc; ++a) {
                if(g_wss.l1_own_state[a] != WS_OWN_ACTIVE) {continue;}
                const int cls = (a < hermite_snap->cohort_has_gas.size() && hermite_snap->cohort_has_gas[a]) ? 1 : 0;
                cls_pos[cls].push_back((int)a);
                n_prom_loc++;
            }
        }
    } catch(...) {
        pre_alloc_ok = 0;
    }
    int pre_alloc_all = 0;
    MPI_Allreduce(&pre_alloc_ok, &pre_alloc_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!pre_alloc_all) {
        ws_l1_release_context_only();
        g_wss.wall_prop_s += (MPI_Wtime() - t0);
        return false;
    }

    long long n_prom_glob = 0;
    int all_prom_glob = 0;
    MPI_Allreduce(&n_prom_loc,   &n_prom_glob,   1, MPI_LONG_LONG, MPI_SUM,  MPI_COMM_WORLD);
    MPI_Allreduce(&all_prom_loc, &all_prom_glob, 1, MPI_INT,       MPI_LAND, MPI_COMM_WORLD);
    if(n_prom_glob <= 0) {
        ws_l1_release_context_only();
        g_wss.wall_prop_s += (MPI_Wtime() - t0);
        return false;
    }

    /* Execute pure on-the-fly ML Neural Potential symplectic KDK rollout when gravity is active. */
    WsNeuralPotResult grav_res{};
    bool use_grav_base = false;
    int actual_reg = io_regime;
#if ML_ANY_GRAVITY_ACTIVE
    if(io_regime == 2) {
        const size_t nc = g_wss.l1_active_idx.size();
        std::vector<particle_data> cP;
        std::vector<gas_cell_data> cC;
        std::vector<uint8_t>       cG;
        std::vector<uint8_t>       cH;
        int grav_alloc_loc = 1;
        if(!from_snap) {
            try {
                cP.resize(nc); cC.resize(nc); cG.assign(nc, 0u); cH.assign(nc, 0u);
                for(size_t a = 0; a < nc; ++a) {
                    const int i = g_wss.l1_active_idx[a];
                    cP[a] = P[i];
#ifdef HERMITE_INTEGRATION
                    cH[a] = eligible_for_hermite(i, P) ? 1u : 0u;
#endif
                    if(P[i].Type == 0 && CellP != nullptr && i < N_gas) {
                        cG[a] = 1u;
                        cC[a] = CellP[i];
                    }
                }
            } catch(...) {
                grav_alloc_loc = 0;
            }
        }
        int grav_alloc_all = 0;
        MPI_Allreduce(&grav_alloc_loc, &grav_alloc_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!grav_alloc_all) {
            ws_l1_release_context_only();
            g_wss.wall_prop_s += (MPI_Wtime() - t0);
            return false;
        }
        const auto &refP = from_snap ? hermite_snap->cohort_t0_P : cP;
        const auto &refC = from_snap ? hermite_snap->cohort_t0_C : cC;
        const auto &refG = from_snap ? hermite_snap->cohort_has_gas : cG;
        const auto &refH = from_snap ? hermite_snap->cohort_hermite_elig : cH;
        const int S_base = (s_idx >= 0 && s_idx < WS_NL1) ? WS_L1_S_LIST[s_idx] : 2;
        const bool pm_kick_open_np = (pm_synced && ti_pm_nat == dti_l1);
        double dtk_pm_open_np = 0.0;
#ifdef PMGRID
        if(pm_kick_open_np) {
            dtk_pm_open_np = get_gravkick_factor(All.Ti_Current, All.Ti_Current + dti_l1 / 2, -1, 0);
        }
#endif
        long long psteps_loc = 0, psteps_glob = 0;
        for(size_t a = 0; a < nc; ++a) {
            const integertime dti_a = (a < pos_dti.size() && pos_dti[a] > 0) ? pos_dti[a] : dti_dom;
            const long long ratio_a = (dti_a > 0 && dti_l1 > dti_a)
                                    ? std::max<long long>((long long)S_base, (long long)(dti_l1 / dti_a))
                                    : (long long)S_base;
            psteps_loc += ratio_a;
        }
        MPI_Allreduce(&psteps_loc, &psteps_glob, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        double est_native_win_s = 0.0;
        if(g_wss.ema_substep_s_per_pstep > 0.0 && psteps_glob > 0) {
            est_native_win_s = g_wss.ema_substep_s_per_pstep * (double)psteps_glob;
        } else {
            const int n_bkt = ws_log10_n_bucket(n_prom_glob);
            if(g_wss.have_substep_s_by_logN[n_bkt] && g_wss.ema_substep_s_by_logN[n_bkt] > 0.0) {
                est_native_win_s = (double)S_base * g_wss.ema_substep_s_by_logN[n_bkt];
            } else if(g_wss.last_substep_dur_s > 0.0) {
                est_native_win_s = (double)S_base * g_wss.last_substep_dur_s;
            }
        }
        if(!(est_native_win_s > 0.0)) {
            g_wss.l1_npot_uncal_defers++;
            if(out_no_backoff) {*out_no_backoff = true;}
            ws_l1_release_context_only();
            g_wss.wall_prop_s += (MPI_Wtime() - t0);
            return false;
        }
        const double deploy_rollout_cap_ms = 0.50 * est_native_win_s * 1000.0;
        const bool ok_npot = ws_run_neural_pot_rollout_collective(
            refP, refC, refG, refH, pos_dti,
            All.Ti_Current, All.Ti_Current + dti_l1, dti_l1, S_base, pm_kick_open_np, dtk_pm_open_np,
            g_wss.l1_pot_binding_set[s_idx], g_wss.l1_pot_gen_bound[s_idx], deploy_rollout_cap_ms, grav_res);
        if(!ok_npot) {
            if(grav_res.diag.budget_precheck) {
                /* Bounded non-growing cooldown avoids repeating host cohort staging on every
                 * consecutive over-budget substep without escalating exponential backoff. */
                if(s_idx >= 0 && s_idx < WS_NL1) {
                    g_wss.l1_backoff_until_substep[s_idx] =
                        std::max(g_wss.l1_backoff_until_substep[s_idx], g_wss.l1_substeps_seen + 4LL);
                }
                if(out_no_backoff) {*out_no_backoff = true;}
            }
            if(grav_res.pot_gen_superseded) {
                ws_l1_bind_pot_context(s_idx, 0ULL, true);
                for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
                    const int l1o = ws_l1_op_sub(2, cls);
                    uint64_t pgen = 0, pcm = 0, ptok = 0;
                    if(g_wss.op_id[WS_N_OPS_L0 + l1o] >= 0 &&
                       ml_schema_dag::get_slot_published_info(g_wss.op_id[WS_N_OPS_L0 + l1o], s_idx, pgen, pcm, ptok) &&
                       pgen > 0ULL) {
                        g_wss.l1_audit_retired_gen[l1o][s_idx] =
                            std::max(g_wss.l1_audit_retired_gen[l1o][s_idx], pgen);
                    }
                }
            }
            ws_l1_release_context_only();
            g_wss.wall_prop_s += (MPI_Wtime() - t0);
            return false;
        }
        actual_reg = 2;
        use_grav_base = true;
        {
            int res_alloc_loc = 1;
            try {
                g_wss.l1_grav_a_roll.resize(nc);
                g_wss.l1_grav_dtk_excess.resize(nc);
                g_wss.l1_grav_dti_sub.resize(nc);
                for(size_t a = 0; a < nc; ++a) {
                    g_wss.l1_grav_a_roll[a]     = Vec3<double>{grav_res.a_grav_x[a], grav_res.a_grav_y[a], grav_res.a_grav_z[a]};
                    g_wss.l1_grav_dtk_excess[a] = (a < grav_res.dtk_excess.size()) ? grav_res.dtk_excess[a] : 0.0;
                    g_wss.l1_grav_dti_sub[a]    = (a < grav_res.dti_sub.size()) ? (integertime)grav_res.dti_sub[a] : 0;
                }
#ifdef HERMITE_INTEGRATION
                g_wss.l1_grav_jerk_roll.resize(nc);
                for(size_t a = 0; a < nc; ++a) {
                    g_wss.l1_grav_jerk_roll[a] = Vec3<double>{grav_res.jerk_x[a], grav_res.jerk_y[a], grav_res.jerk_z[a]};
                }
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && (SINGLE_STAR_TIMESTEPPING > 0)
                g_wss.l1_grav_com_roll.resize(nc);
                g_wss.l1_grav_comp_dx_roll.resize(nc);
                g_wss.l1_grav_comp_dv_roll.resize(nc);
                for(size_t a = 0; a < nc; ++a) {
                    g_wss.l1_grav_com_roll[a]     = Vec3<double>{grav_res.com_grav_x[a], grav_res.com_grav_y[a], grav_res.com_grav_z[a]};
                    g_wss.l1_grav_comp_dx_roll[a] = Vec3<double>{grav_res.comp_dx1[a], grav_res.comp_dy1[a], grav_res.comp_dz1[a]};
                    g_wss.l1_grav_comp_dv_roll[a] = Vec3<double>{grav_res.comp_dvx1[a], grav_res.comp_dvy1[a], grav_res.comp_dvz1[a]};
                }
#endif
            } catch(...) {
                res_alloc_loc = 0;
            }
            int res_alloc_all = 0;
            MPI_Allreduce(&res_alloc_loc, &res_alloc_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(!res_alloc_all) {
                ws_l1_release_context_only();
                g_wss.wall_prop_s += (MPI_Wtime() - t0);
                return false;
            }
            g_wss.l1_grav_used = true;
        }
    }
#else
    (void)l1_bin;
    actual_reg = 0;
#endif
    io_regime = actual_reg;
    g_wss.l1_active_regime = actual_reg;

    int need_cls_loc[WS_N_CLASSES]{}, need_cls_glob[WS_N_CLASSES]{};
    for(int cls = 0; cls < WS_N_CLASSES; ++cls) {need_cls_loc[cls] = cls_pos[cls].empty() ? 0 : 1;}
    MPI_Allreduce(need_cls_loc, need_cls_glob, WS_N_CLASSES, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    /* Pure conservative Neural Potential for collisionless gravity (cls == 0 && use_grav_base):
     * NEVER acquire or apply a non-symplectic (dx, dv) MLP residual on collisionless gravity! */
    const bool pure_npot_cl = (use_grav_base && actual_reg == 2);
    ml_schema_dag::SchemaModelLease leases[WS_N_CLASSES]{};
    int has_lease[WS_N_CLASSES]{};
    int ok_lease_loc = (need_cls_glob[0] || need_cls_glob[1]) ? 1 : 0;
    for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
        if(!need_cls_glob[cls]) {continue;}
        if(cls == 0 && pure_npot_cl) {continue;}
        const int op = WS_N_OPS_L0 + ws_l1_op_sub(actual_reg, cls);
        if(g_wss.op_id[op] >= 0 && ml_schema_dag::acquire_lease(g_wss.op_id[op], s_idx, leases[cls])) {
            has_lease[cls] = 1;
        } else {
            ok_lease_loc = 0;
        }
    }
    int ok_lease_all = 0;
    MPI_Allreduce(&ok_lease_loc, &ok_lease_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!ok_lease_all) {
        for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
            if(has_lease[cls]) {(void)ml_schema_dag::release_lease(leases[cls], nullptr);}
        }
        ws_l1_release_context_only();
        g_wss.wall_prop_s += (MPI_Wtime() - t0);
        return false;
    }

    g_wss.l1_y_res.resize(g_wss.l1_active_idx.size());
    ws_ensure_global_kinematics();

    int all_ok_loc = 1;
    long long n_demoted_loc = 0;
    long long n_ood_zero_res_loc = 0;
    long long n_grav_cl_tot_loc = 0;
    if(!g_wss.d_eval_x)   {g_wss.d_eval_x   = (double *)gizmo_gpu_alloc_device((size_t)WS_TILE_N * WS_IN_DIM * sizeof(double), "ml_ws_eval_x");}
    if(!g_wss.d_eval_y)   {g_wss.d_eval_y   = (double *)gizmo_gpu_alloc_device((size_t)WS_TILE_N * WS_OUT_DIM * sizeof(double), "ml_ws_eval_y");}
    if(!g_wss.d_eval_ood) {g_wss.d_eval_ood = (uint8_t *)gizmo_gpu_alloc_device((size_t)WS_TILE_N * sizeof(uint8_t), "ml_ws_eval_ood");}
    if(!g_wss.d_eval_x || !g_wss.d_eval_y || !g_wss.d_eval_ood) {
        all_ok_loc = 0;
    } else {
        std::vector<double>  h_x, h_y;
        std::vector<uint8_t> h_o, h_feat_ok;
        std::vector<WsBasis> h_b;
        (void)pm_synced;

        for(int cls = 0; cls < WS_N_CLASSES && all_ok_loc; ++cls) {
            const std::vector<int> &pv = cls_pos[cls];
            if(pv.empty()) {continue;}
            if(cls == 0 && pure_npot_cl) {
                /* Pure conservative Neural Potential KDK rollout: ZERO non-symplectic (dx, dv) MLP kick! */
                const int n_cls = (int)pv.size();
                for(int t = 0; t < n_cls; ++t) {
                    const int pos = pv[(size_t)t];
                    if((size_t)pos >= grav_res.x_t1.size()) {all_ok_loc = 0; break;}
                    const double xb[3] = {grav_res.x_t1[(size_t)pos], grav_res.y_t1[(size_t)pos], grav_res.z_t1[(size_t)pos]};
                    const double vb[3] = {grav_res.v_pre_x[(size_t)pos], grav_res.v_pre_y[(size_t)pos], grav_res.v_pre_z[(size_t)pos]};
                    bool row_ok = true;
                    for(int d = 0; d < 3; ++d) {
                        if(!std::isfinite(xb[d]) || !std::isfinite(vb[d])) {row_ok = false; break;}
                    }
                    if(!row_ok) {
                        g_wss.l1_own_state[(size_t)pos] = WS_OWN_NONE;
                        n_demoted_loc++;
                        continue;
                    }
                    WsResidual &r = g_wss.l1_y_res[(size_t)pos];
                    r = WsResidual{};
                    r.x_tgt[0] = xb[0]; r.x_tgt[1] = xb[1]; r.x_tgt[2] = xb[2];
                    r.v_tgt[0] = vb[0]; r.v_tgt[1] = vb[1]; r.v_tgt[2] = vb[2];
                    r.u_tgt    = 1.0;
#ifdef MAGNETIC
                    r.B_tgt[0] = r.B_tgt[1] = r.B_tgt[2] = 0.0;
#endif
                    n_grav_cl_tot_loc++;
                }
                continue;
            }
            const int d_out = (cls == 0) ? WS_OUT_DIM_CL : WS_OUT_DIM_GAS;
            const int n_cls = (int)pv.size();
            for(int base = 0; base < n_cls && all_ok_loc; base += WS_TILE_N) {
                const int n_tile = std::min(WS_TILE_N, n_cls - base);
                h_x.resize((size_t)n_tile * WS_IN_DIM);
                h_y.resize((size_t)n_tile * (size_t)d_out);
                h_o.resize((size_t)n_tile);
                h_feat_ok.resize((size_t)n_tile);
                h_b.resize((size_t)n_tile);
                const double t_ext0 = MPI_Wtime();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n_tile >= 1024)
#endif
                for(int t = 0; t < n_tile; ++t) {
                    const int pos = pv[(size_t)(base + t)];
                    const int i   = g_wss.l1_active_idx[(size_t)pos];
                    const WsKinScales ks_l1 = ws_pack_kin_scales();
                    const bool ext_ok = from_snap
                        ? ws_extract_features_ngas(pos, (int)hermite_snap->cohort_t0_C.size(),
                                                   hermite_snap->cohort_t0_P.data(),
                                                   (pos < (int)hermite_snap->cohort_has_gas.size() && hermite_snap->cohort_has_gas[(size_t)pos])
                                                       ? hermite_snap->cohort_t0_C.data() : nullptr,
                                                   dti_l1, pos_dti[(size_t)pos], ks_l1,
                                                   &h_x[(size_t)t * WS_IN_DIM], h_b[(size_t)t])
                        : ws_extract_features(i, P, CellP, dti_l1, pos_dti[(size_t)pos], ks_l1,
                                              &h_x[(size_t)t * WS_IN_DIM], h_b[(size_t)t]);
                    if(ext_ok) {
                        h_feat_ok[(size_t)t] = 1u;
                    } else {
                        h_feat_ok[(size_t)t] = 0u;
                        for(int d = 0; d < WS_IN_DIM; ++d) {h_x[(size_t)t * WS_IN_DIM + (size_t)d] = 0.0;}
                    }
                }
                const double t_gpu0 = MPI_Wtime();
                g_wss.wall_prop_ext_s += (t_gpu0 - t_ext0);
                if(!gizmo_gpu_copy_to_device_staged(g_wss.d_eval_x, h_x.data(), (size_t)n_tile * WS_IN_DIM * sizeof(double)) ||
                   !ml_schema_dag::eval_batch_device(leases[cls], g_wss.d_eval_x, g_wss.d_eval_y, g_wss.d_eval_ood, (uint64_t)n_tile, 0.35, nullptr) ||
                   !gizmo_gpu_copy_from_device_staged(h_y.data(), g_wss.d_eval_y, (size_t)n_tile * (size_t)d_out * sizeof(double)) ||
                   !gizmo_gpu_copy_from_device_staged(h_o.data(), g_wss.d_eval_ood, (size_t)n_tile * sizeof(uint8_t))) {
                    all_ok_loc = 0;
                    break;
                }
                const double t_base0 = MPI_Wtime();
                g_wss.wall_prop_gpu_s += (t_base0 - t_gpu0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:n_demoted_loc,n_ood_zero_res_loc,n_grav_cl_tot_loc) if(n_tile >= 1024)
#endif
                for(int t = 0; t < n_tile; ++t) {
                    const int pos = pv[(size_t)(base + t)];
                    const int i   = g_wss.l1_active_idx[(size_t)pos];
                    const bool is_gas_row = from_snap
                        ? (cls == 1 && (size_t)pos < hermite_snap->cohort_has_gas.size() && hermite_snap->cohort_has_gas[(size_t)pos])
                        : (cls == 1 && CellP != nullptr && i < N_gas);
                    const bool has_grav_row = (use_grav_base && !is_gas_row && (size_t)pos < grav_res.x_t1.size());
                    if(has_grav_row) {n_grav_cl_tot_loc++;}
                    const bool residual_ood = (!h_feat_ok[(size_t)t] || !h_o[(size_t)t]);
                    if(residual_ood && !has_grav_row) {
                        g_wss.l1_own_state[(size_t)pos] = WS_OWN_NONE;
                        n_demoted_loc++;
                        continue;
                    }
                    const double *yo = &h_y[(size_t)t * (size_t)d_out];
                    const WsBasis &b = h_b[(size_t)t];
                    WsResidual &r = g_wss.l1_y_res[(size_t)pos];
                    double dx[3] = {0.0, 0.0, 0.0}, dv[3] = {0.0, 0.0, 0.0};
                    if(residual_ood) {
                        n_ood_zero_res_loc++;
                    } else {
                        for(int m = 0; m < WS_NVEC; ++m) {
                            const double cx = ws_asinh_decode(yo[m]);
                            const double cv = ws_asinh_decode(yo[WS_NVEC + m]);
                            for(int d = 0; d < 3; ++d) {
                                dx[d] += cx * b.w[m][d];
                                dv[d] += cv * b.w[m][d];
                            }
                        }
                    }
                    const particle_data &p_src = from_snap ? hermite_snap->cohort_t0_P[(size_t)pos] : P[i];
                    const gas_cell_data *c_src_ptr = is_gas_row ? (from_snap ? &hermite_snap->cohort_t0_C[(size_t)pos] : &CellP[i]) : nullptr;
                    double xb[3], vb[3];
                    if(use_grav_base && (size_t)pos < grav_res.x_t1.size()) {
                        xb[0] = grav_res.x_t1[(size_t)pos];    vb[0] = grav_res.v_pre_x[(size_t)pos];
                        xb[1] = grav_res.y_t1[(size_t)pos];    vb[1] = grav_res.v_pre_y[(size_t)pos];
                        xb[2] = grav_res.z_t1[(size_t)pos];    vb[2] = grav_res.v_pre_z[(size_t)pos];
                    } else {
                        for(int d = 0; d < 3; ++d) {
                            xb[d] = (double)p_src.Pos[d];
                            vb[d] = (double)p_src.Vel[d];
                        }
                    }
                    bool row_ok = true;
                    for(int d = 0; d < 3; ++d) {
                        const double xt = residual_ood ? xb[d] : (xb[d] + dx[d] * b.h_i);
                        const double vt = residual_ood ? vb[d] : (vb[d] + dv[d] * b.v_sig);
                        if(!std::isfinite(xt) || !std::isfinite(vt)) {row_ok = false; break;}
                        r.x_tgt[d] = xt;
                        r.v_tgt[d] = vt;
                    }
                    if(row_ok && is_gas_row) {
                        const double dxi = ws_asinh_decode(yo[2 * WS_NVEC]);
                        if(!std::isfinite(dxi) || fabs(dxi) > 1.5) {
                            row_ok = false;
                        } else {
                            const double ut = (double)c_src_ptr->InternalEnergy * exp(dxi);
                            if(!std::isfinite(ut) || ut <= All.MinEgySpec) {
                                row_ok = false;
                            } else {
                                r.u_tgt = ut;
#ifdef MAGNETIC
                                double dB[3] = {0.0, 0.0, 0.0};
                                for(int m = 0; m < WS_NVEC; ++m) {
                                    const double cb = ws_asinh_decode(yo[2 * WS_NVEC + 1 + m]);
                                    for(int d = 0; d < 3; ++d) {dB[d] += cb * b.w[m][d];}
                                }
                                for(int d = 0; d < 3; ++d) {
                                    const double bt = (double)c_src_ptr->B[d] + dB[d] * b.b_scale;
                                    if(!std::isfinite(bt)) {row_ok = false; break;}
                                    r.B_tgt[d] = bt;
                                }
#endif
                            }
                        }
                    } else if(row_ok) {
                        r.u_tgt = 0.0;
#ifdef MAGNETIC
                        for(int d = 0; d < 3; ++d) {r.B_tgt[d] = 0.0;}
#endif
                    }
                    if(!row_ok) {
                        g_wss.l1_own_state[(size_t)pos] = WS_OWN_NONE;
                        n_demoted_loc++;
                    }
                }
                g_wss.wall_prop_base_s += (MPI_Wtime() - t_base0);
            }
        }
        g_wss.n_ood_demoted_tot += n_demoted_loc;
    }

    for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
        if(has_lease[cls]) {(void)ml_schema_dag::release_lease(leases[cls], nullptr);}
    }

    long long ood_zr_loc[2] = {n_ood_zero_res_loc, n_grav_cl_tot_loc};
    long long ood_zr_glob[2]{};
    MPI_Allreduce(ood_zr_loc, ood_zr_glob, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if(ood_zr_glob[1] > 0LL && ood_zr_glob[0] * 4LL > ood_zr_glob[1]) {
        all_ok_loc = 0;
    }

    int all_ok_glob = 0;
    MPI_Allreduce(&all_ok_loc, &all_ok_glob, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    long long final_prom_loc = 0;
    int final_all_loc = all_prom_loc;
    if(all_ok_glob) {
        /* Stamp O(1) lookup table for particle_is_promoted(i) strictly on promoted L1 indices! */
        if((int)g_wss.l1_assign_mark.size() < NumPart) {
            g_wss.l1_assign_mark.assign((size_t)NumPart, 0u);
            g_wss.l1_assign_stamp = 0u;
        }
        g_wss.l1_assign_stamp++;
        if(g_wss.l1_assign_stamp == 0u) {
            std::fill(g_wss.l1_assign_mark.begin(), g_wss.l1_assign_mark.end(), 0u);
            g_wss.l1_assign_stamp = 1u;
        }
        /* O(N_sub) stamped reverse lookup (never O(NumPart) assign per L1 proposal!) */
        if((int)g_wss.l1_pos_mark.size() < NumPart) {
            g_wss.l1_pos_mark.resize((size_t)NumPart, 0u);
            g_wss.l1_pos_of_slot.resize((size_t)NumPart, -1);
        }
        g_wss.l1_pos_stamp++;
        if(g_wss.l1_pos_stamp == 0u) {
            std::fill(g_wss.l1_pos_mark.begin(), g_wss.l1_pos_mark.end(), 0u);
            g_wss.l1_pos_stamp = 1u;
        }
        for(size_t a = 0; a < g_wss.l1_active_idx.size(); ++a) {
            const int i = g_wss.l1_active_idx[a];
            if(i >= 0 && (size_t)i < g_wss.l1_pos_of_slot.size()) {
                g_wss.l1_pos_mark[(size_t)i]    = g_wss.l1_pos_stamp;
                g_wss.l1_pos_of_slot[(size_t)i] = (int)a;
            }
            if(g_wss.l1_own_state[a] == WS_OWN_ACTIVE) {
                if(i >= 0 && i < NumPart) {
                    g_wss.l1_assign_mark[(size_t)i] = g_wss.l1_assign_stamp;
                    final_prom_loc++;
                }
            } else {
                final_all_loc = 0;
            }
        }
    }
    long long final_prom_glob = 0;
    int final_all_glob = 0;
    MPI_Allreduce(&final_prom_loc, &final_prom_glob, 1, MPI_LONG_LONG, MPI_SUM,  MPI_COMM_WORLD);
    MPI_Allreduce(&final_all_loc,  &final_all_glob,  1, MPI_INT,       MPI_LAND, MPI_COMM_WORLD);
    if(!all_ok_glob || final_prom_glob <= 0) {
        ws_l1_release_context_only();
        g_wss.wall_prop_s += (MPI_Wtime() - t0);
        return false;
    }
    g_wss.l1_all_promoted = (final_all_glob != 0);
    g_wss.wall_prop_s += (MPI_Wtime() - t0);
    return true;
}

/* Record deduplicated L1 audit provenance into target reservoir (l0_nested_prov or standalone temp). */
static void ws_l1_record_provenance(WsL1NestedProv &prov)
{
    if(g_wss.l1_s_idx < 0 || g_wss.l1_s_idx >= WS_NL1) {return;}
    for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
        if(g_wss.l1_cert_mask[cls] == 0ULL || g_wss.l1_active_gen[cls] == 0ULL) {continue;}
        const WsL1Participant part{cls, g_wss.l1_s_idx, g_wss.l1_active_gen[cls], g_wss.l1_active_regime, 0};
        bool found_p = false;
        for(const auto &ep : prov.participants) {
            if(ep.cls == part.cls && ep.s_idx == part.s_idx && ep.pub_gen == part.pub_gen) {found_p = true; break;}
        }
        if(!found_p) {prov.participants.push_back(part);}

        /* Collect up to WS_L1_PROV_PER_GROUP distinct keys per deployed stratum on this rank. */
        for(int jb = 0; jb < WS_N_STRATA_L1; ++jb) {
            if((g_wss.l1_cert_mask[cls] & (1ULL << jb)) == 0ULL) {continue;}
            int gidx = -1;
            for(size_t g = 0; g < prov.groups.size(); ++g) {
                if(prov.groups[g].cls == cls && prov.groups[g].s_idx == g_wss.l1_s_idx &&
                   prov.groups[g].stratum == jb && prov.groups[g].pub_gen == g_wss.l1_active_gen[cls]) {
                    gidx = (int)g;
                    break;
                }
            }
            if(gidx < 0) {
                if((int)prov.groups.size() >= WS_L1_MAX_PROV_GROUPS) {
                    bool found_o = false;
                    for(const auto &op : prov.overflow_participants) {
                        if(op.cls == part.cls && op.s_idx == part.s_idx && op.pub_gen == part.pub_gen) {found_o = true; break;}
                    }
                    if(!found_o) {prov.overflow_participants.push_back(part);}
                    continue;
                }
                WsL1ProvGroup ng{};
                ng.cls = cls;
                ng.s_idx = g_wss.l1_s_idx;
                ng.stratum = jb;
                ng.pub_gen = g_wss.l1_active_gen[cls];
                prov.groups.push_back(ng);
                gidx = (int)prov.groups.size() - 1;
            }
            WsL1ProvGroup &grp = prov.groups[(size_t)gidx];
            if((int)grp.keys.size() >= WS_L1_PROV_PER_GROUP) {continue;}
            for(size_t a = 0; a < g_wss.l1_active_idx.size() && (int)grp.keys.size() < WS_L1_PROV_PER_GROUP; ++a) {
                if(g_wss.l1_own_state[a] != WS_OWN_ACTIVE) {continue;}
                if((int)g_wss.l1_stratum_of[a] != jb) {continue;}
                const int i = g_wss.l1_active_idx[a];
                if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
                const int icls = (P[i].Type == 0 && CellP != nullptr && i < N_gas) ? 1 : 0;
                if(icls != cls) {continue;}
                const WsIdentKey k{(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number,
                                   (uint64_t)P[i].ID_generation, (int32_t)P[i].Type, 0};
                bool dup = false;
                for(const auto &ek : grp.keys) {if(ws_ident_eq(ek, k)) {dup = true; break;}}
                if(!dup) {grp.keys.push_back(k);}
            }
        }
    }
}

/* Merge pre-migration staged provenance into persistent target reservoir (capped at WS_L1_MAX_PROV_GROUPS). */
static void ws_l1_merge_provenance(WsL1NestedProv &dst, const WsL1NestedProv &src)
{
    for(const auto &part : src.participants) {
        bool found_p = false;
        for(const auto &ep : dst.participants) {
            if(ep.cls == part.cls && ep.s_idx == part.s_idx && ep.pub_gen == part.pub_gen) {found_p = true; break;}
        }
        if(!found_p) {dst.participants.push_back(part);}
    }
    for(const auto &op : src.overflow_participants) {
        bool found_o = false;
        for(const auto &eo : dst.overflow_participants) {
            if(eo.cls == op.cls && eo.s_idx == op.s_idx && eo.pub_gen == op.pub_gen) {found_o = true; break;}
        }
        if(!found_o) {dst.overflow_participants.push_back(op);}
    }
    for(const auto &sg : src.groups) {
        int gidx = -1;
        for(size_t g = 0; g < dst.groups.size(); ++g) {
            if(dst.groups[g].cls == sg.cls && dst.groups[g].s_idx == sg.s_idx &&
               dst.groups[g].stratum == sg.stratum && dst.groups[g].pub_gen == sg.pub_gen) {
                gidx = (int)g;
                break;
            }
        }
        if(gidx < 0) {
            if((int)dst.groups.size() >= WS_L1_MAX_PROV_GROUPS) {
                const WsL1Participant part{sg.cls, sg.s_idx, sg.pub_gen, g_wss.l1_active_regime, 0};
                bool found_o = false;
                for(const auto &eo : dst.overflow_participants) {
                    if(eo.cls == part.cls && eo.s_idx == part.s_idx && eo.pub_gen == part.pub_gen) {found_o = true; break;}
                }
                if(!found_o) {dst.overflow_participants.push_back(part);}
                continue;
            }
            dst.groups.push_back(sg);
        } else {
            WsL1ProvGroup &dg = dst.groups[(size_t)gidx];
            for(const auto &k : sg.keys) {
                if((int)dg.keys.size() >= WS_L1_PROV_PER_GROUP) {break;}
                bool dup = false;
                for(const auto &ek : dg.keys) {if(ws_ident_eq(ek, k)) {dup = true; break;}}
                if(!dup) {dg.keys.push_back(k);}
            }
        }
    }
}

/* Snapshot live ML endpoint states for all provenance groups across ALL ranks before audit rollback to t_0:
 * - Globally deduplicates original reservoir keys per (cls, s_idx, pub_gen, stratum) BEFORE snapshotting
 *   so migrated particles are resolved on their current rank AND orig_reservoir_n NEVER shrinks on loss. */
static void ws_l1_snapshot_audit_groups(const WsL1NestedProv &prov, WsPendingAudit &aud)
{
    aud.l1_groups.clear();
    aud.l1_participants.clear();
    aud.l1_overflow.clear();

    /* Globally union participants and overflow_participants across ranks so every rank agrees. */
    auto allgather_parts = [](const std::vector<WsL1Participant> &loc, std::vector<WsL1Participant> &out) {
        const int nb = (int)(loc.size() * sizeof(WsL1Participant));
        std::vector<int> rcnt(NTask, 0), rdisp(NTask, 0);
        MPI_Allgather(&nb, 1, MPI_INT, rcnt.data(), 1, MPI_INT, MPI_COMM_WORLD);
        int tot = 0;
        for(int r = 0; r < NTask; ++r) {rdisp[r] = tot; tot += rcnt[r];}
        if(tot <= 0) {return;}
        out.resize((size_t)tot / sizeof(WsL1Participant));
        MPI_Allgatherv(loc.empty() ? nullptr : loc.data(), nb, MPI_BYTE,
                       out.data(), rcnt.data(), rdisp.data(), MPI_BYTE, MPI_COMM_WORLD);
        auto pless = [](const WsL1Participant &a, const WsL1Participant &b) {
            if(a.cls != b.cls)       {return a.cls < b.cls;}
            if(a.s_idx != b.s_idx)   {return a.s_idx < b.s_idx;}
            if(a.regime != b.regime) {return a.regime < b.regime;}
            return a.pub_gen < b.pub_gen;
        };
        auto peq = [](const WsL1Participant &a, const WsL1Participant &b) {
            return a.cls == b.cls && a.s_idx == b.s_idx && a.regime == b.regime && a.pub_gen == b.pub_gen;
        };
        std::sort(out.begin(), out.end(), pless);
        out.erase(std::unique(out.begin(), out.end(), peq), out.end());
    };
    allgather_parts(prov.participants, aud.l1_participants);
    allgather_parts(prov.overflow_participants, aud.l1_overflow);

    struct WsTaggedProvKey {
        int32_t    cls;
        int32_t    s_idx;
        int32_t    stratum;
        int32_t    pad;
        uint64_t   pub_gen;
        WsIdentKey key;
    };
    std::vector<WsTaggedProvKey> loc_pk;
    for(const auto &g : prov.groups) {
        for(const auto &k : g.keys) {
            loc_pk.push_back({g.cls, g.s_idx, g.stratum, 0, g.pub_gen, k});
        }
    }
    const int nb_pk = (int)(loc_pk.size() * sizeof(WsTaggedProvKey));
    std::vector<int> rcnt_pk(NTask, 0), rdisp_pk(NTask, 0);
    MPI_Allgather(&nb_pk, 1, MPI_INT, rcnt_pk.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int tot_pk = 0;
    for(int r = 0; r < NTask; ++r) {rdisp_pk[r] = tot_pk; tot_pk += rcnt_pk[r];}
    if(tot_pk <= 0) {return;}

    std::vector<WsTaggedProvKey> all_pk((size_t)tot_pk / sizeof(WsTaggedProvKey));
    MPI_Allgatherv(loc_pk.empty() ? nullptr : loc_pk.data(), nb_pk, MPI_BYTE,
                   all_pk.data(), rcnt_pk.data(), rdisp_pk.data(), MPI_BYTE, MPI_COMM_WORLD);
    auto pk_less = [](const WsTaggedProvKey &a, const WsTaggedProvKey &b) {
        if(a.cls != b.cls)         {return a.cls < b.cls;}
        if(a.s_idx != b.s_idx)     {return a.s_idx < b.s_idx;}
        if(a.pub_gen != b.pub_gen) {return a.pub_gen < b.pub_gen;}
        if(a.stratum != b.stratum) {return a.stratum < b.stratum;}
        return ws_ident_less(a.key, b.key);
    };
    auto pk_eq = [](const WsTaggedProvKey &a, const WsTaggedProvKey &b) {
        return a.cls == b.cls && a.s_idx == b.s_idx && a.pub_gen == b.pub_gen &&
               a.stratum == b.stratum && ws_ident_eq(a.key, b.key);
    };
    std::sort(all_pk.begin(), all_pk.end(), pk_less);
    all_pk.erase(std::unique(all_pk.begin(), all_pk.end(), pk_eq), all_pk.end());

    /* Resolve every surviving key on its CURRENT owning rank (invariant across migration!). */
    std::vector<WsIdentKey> all_keys;
    all_keys.reserve(all_pk.size());
    for(const auto &pk : all_pk) {all_keys.push_back(pk.key);}
    std::sort(all_keys.begin(), all_keys.end(), ws_ident_less);
    all_keys.erase(std::unique(all_keys.begin(), all_keys.end(), ws_ident_eq), all_keys.end());
    std::vector<int> key_gcnt;
    ws_count_identities_global(all_keys, key_gcnt);

    WsIdentBloom bloom{};
    for(const auto &k : all_keys) {bloom.insert(k);}
    std::vector<int> key_to_pidx(all_keys.size(), -1);
    for(int i = 0; i < NumPart; ++i) {
        if(P[i].Mass <= 0.0) {continue;}
        const WsIdentKey q{(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number,
                           (uint64_t)P[i].ID_generation, (int32_t)P[i].Type, 0};
        if(!bloom.maybe_contains(q)) {continue;}
        auto it = std::lower_bound(all_keys.begin(), all_keys.end(), q, ws_ident_less);
        if(it != all_keys.end() && ws_ident_eq(*it, q)) {
            const size_t pos = (size_t)(it - all_keys.begin());
            if(key_gcnt[pos] == 1) {key_to_pidx[pos] = i;}
        }
    }

    size_t gi = 0;
    while(gi < all_pk.size()) {
        size_t gj = gi + 1;
        while(gj < all_pk.size() &&
              all_pk[gj].cls == all_pk[gi].cls &&
              all_pk[gj].s_idx == all_pk[gi].s_idx &&
              all_pk[gj].pub_gen == all_pk[gi].pub_gen &&
              all_pk[gj].stratum == all_pk[gi].stratum) {gj++;}
        WsL1AuditGroupSnap snap{};
        snap.cls              = all_pk[gi].cls;
        snap.s_idx            = all_pk[gi].s_idx;
        snap.stratum          = all_pk[gi].stratum;
        snap.orig_reservoir_n = (int32_t)(gj - gi); /* preserved original globally deduplicated denominator */
        snap.pub_gen          = all_pk[gi].pub_gen;
        for(size_t m = gi; m < gj; ++m) {
            const WsIdentKey &k = all_pk[m].key;
            auto it = std::lower_bound(all_keys.begin(), all_keys.end(), k, ws_ident_less);
            if(it == all_keys.end() || !ws_ident_eq(*it, k)) {continue;}
            const int i = key_to_pidx[(size_t)(it - all_keys.begin())];
            if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
            WsAuditSample s{};
            s.key = k;
            s.has_cell = (P[i].Type == 0 && CellP != nullptr && i < N_gas) ? 1 : 0;
            for(int d = 0; d < 3; ++d) {
                s.pos[d] = (double)P[i].Pos[d];
                s.vel[d] = (double)P[i].Vel[d];
            }
            s.u_int = s.has_cell ? (double)CellP[i].InternalEnergy : 0.0;
            const int tp = (P[i].Type >= 0 && P[i].Type < 6) ? P[i].Type : 0;
            s.h_scale = DMAX((double)P[i].KernelRadius, DMAX(g_wss.h_med_type[tp], 1.0e-30));
            s.v_scale = DMAX(g_wss.v_rms_type[tp], 1.0e-30);
            snap.samples.push_back(s);
        }
        aud.l1_groups.push_back(std::move(snap));
        gi = gj;
    }
}

/* Verify L1 provenance groups at exact native replay endpoint t1:
 * - Returns true iff ALL groups pass RMS checks (dx, dv, du <= 0.15).
 * - Populates covered_parts with participating (cls, s_idx, pub_gen) whose EVERY deployed stratum
 *   achieved n_matched_unique >= min(16, orig_reservoir_n) with >= 1 match and not overflowed. */
static bool ws_l1_verify_audit_groups(const WsPendingAudit &aud,
                                      std::vector<WsL1Participant> &covered_parts,
                                      double &out_max_dx, double &out_max_dv, double &out_max_du)
{
    covered_parts.clear();
    out_max_dx = out_max_dv = out_max_du = 0.0;
    if(aud.l1_participants.empty()) {return true;}

    struct WsGroupHdr {
        int32_t  cls;
        int32_t  s_idx;
        int32_t  stratum;
        int32_t  orig_reservoir_n;
        uint64_t pub_gen;
    };
    std::vector<WsGroupHdr> loc_hdrs;
    loc_hdrs.reserve(aud.l1_groups.size());
    for(const auto &g : aud.l1_groups) {
        loc_hdrs.push_back({g.cls, g.s_idx, g.stratum, g.orig_reservoir_n, g.pub_gen});
    }
    const int nb_h = (int)(loc_hdrs.size() * sizeof(WsGroupHdr));
    std::vector<int> rcnt_h(NTask, 0), rdisp_h(NTask, 0);
    MPI_Allgather(&nb_h, 1, MPI_INT, rcnt_h.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int tot_h = 0;
    for(int r = 0; r < NTask; ++r) {rdisp_h[r] = tot_h; tot_h += rcnt_h[r];}
    std::vector<WsGroupHdr> exp_hdrs;
    if(tot_h > 0) {
        std::vector<WsGroupHdr> raw_hdrs((size_t)tot_h / sizeof(WsGroupHdr));
        MPI_Allgatherv(loc_hdrs.empty() ? nullptr : loc_hdrs.data(), nb_h, MPI_BYTE,
                       raw_hdrs.data(), rcnt_h.data(), rdisp_h.data(), MPI_BYTE, MPI_COMM_WORLD);
        auto hdr_less = [](const WsGroupHdr &a, const WsGroupHdr &b) {
            if(a.cls != b.cls)         {return a.cls < b.cls;}
            if(a.s_idx != b.s_idx)     {return a.s_idx < b.s_idx;}
            if(a.pub_gen != b.pub_gen) {return a.pub_gen < b.pub_gen;}
            if(a.stratum != b.stratum) {return a.stratum < b.stratum;}
            return a.orig_reservoir_n > b.orig_reservoir_n;
        };
        std::sort(raw_hdrs.begin(), raw_hdrs.end(), hdr_less);
        for(const auto &h : raw_hdrs) {
            if(!exp_hdrs.empty()) {
                const auto &p = exp_hdrs.back();
                if(p.cls == h.cls && p.s_idx == h.s_idx && p.pub_gen == h.pub_gen && p.stratum == h.stratum) {continue;}
            }
            exp_hdrs.push_back(h);
        }
    }

    struct WsTaggedAuditSample {
        int32_t cls;
        int32_t s_idx;
        int32_t stratum;
        int32_t pad;
        uint64_t pub_gen;
        WsAuditSample samp;
    };
    std::vector<WsTaggedAuditSample> loc_ts;
    for(const auto &g : aud.l1_groups) {
        for(const auto &s : g.samples) {
            loc_ts.push_back({g.cls, g.s_idx, g.stratum, 0, g.pub_gen, s});
        }
    }
    const int nb = (int)(loc_ts.size() * sizeof(WsTaggedAuditSample));
    std::vector<int> rcnt(NTask, 0), rdisp(NTask, 0);
    MPI_Allgather(&nb, 1, MPI_INT, rcnt.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int tot = 0;
    for(int r = 0; r < NTask; ++r) {rdisp[r] = tot; tot += rcnt[r];}
    if(tot <= 0) {return true;}

    std::vector<WsTaggedAuditSample> all_ts((size_t)tot / sizeof(WsTaggedAuditSample));
    MPI_Allgatherv(loc_ts.empty() ? nullptr : loc_ts.data(), nb, MPI_BYTE,
                   all_ts.data(), rcnt.data(), rdisp.data(), MPI_BYTE, MPI_COMM_WORLD);

    /* Group by (cls, s_idx, pub_gen, stratum) and deduplicate keys globally across ranks! */
    auto grp_less = [](const WsTaggedAuditSample &a, const WsTaggedAuditSample &b) {
        if(a.cls != b.cls)         {return a.cls < b.cls;}
        if(a.s_idx != b.s_idx)     {return a.s_idx < b.s_idx;}
        if(a.pub_gen != b.pub_gen) {return a.pub_gen < b.pub_gen;}
        if(a.stratum != b.stratum) {return a.stratum < b.stratum;}
        return ws_ident_less(a.samp.key, b.samp.key);
    };
    std::sort(all_ts.begin(), all_ts.end(), grp_less);

    /* Deduplicate identical keys within the same group. */
    std::vector<WsTaggedAuditSample> uniq_ts;
    uniq_ts.reserve(all_ts.size());
    for(const auto &t : all_ts) {
        if(!uniq_ts.empty()) {
            const auto &p = uniq_ts.back();
            if(p.cls == t.cls && p.s_idx == t.s_idx && p.pub_gen == t.pub_gen &&
               p.stratum == t.stratum && ws_ident_eq(p.samp.key, t.samp.key)) {continue;}
        }
        uniq_ts.push_back(t);
    }

    /* Count global identity multiplicity once for all unique keys across all groups. */
    std::vector<WsIdentKey> all_ids;
    all_ids.reserve(uniq_ts.size());
    for(const auto &t : uniq_ts) {all_ids.push_back(t.samp.key);}
    std::sort(all_ids.begin(), all_ids.end(), ws_ident_less);
    all_ids.erase(std::unique(all_ids.begin(), all_ids.end(), ws_ident_eq), all_ids.end());
    std::vector<int> id_gcnt;
    ws_count_identities_global(all_ids, id_gcnt);

    /* Map unique native particles at t1 on this rank. */
    WsIdentBloom bloom{};
    for(const auto &k : all_ids) {bloom.insert(k);}
    std::vector<int> id_to_pidx(all_ids.size(), -1);
    for(int i = 0; i < NumPart; ++i) {
        if(P[i].Mass <= 0.0) {continue;}
        const WsIdentKey q{(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number,
                           (uint64_t)P[i].ID_generation, (int32_t)P[i].Type, 0};
        if(!bloom.maybe_contains(q)) {continue;}
        auto it = std::lower_bound(all_ids.begin(), all_ids.end(), q, ws_ident_less);
        if(it != all_ids.end() && ws_ident_eq(*it, q)) {
            const size_t pos = (size_t)(it - all_ids.begin());
            if(id_gcnt[pos] == 1) {id_to_pidx[pos] = i;}
        }
    }

    /* Evaluate each distinct (cls, s_idx, pub_gen, stratum) group. */
    struct GrpResult {
        int32_t cls, s_idx, stratum;
        uint64_t pub_gen;
        bool rms_ok;
        bool cov_ok;
    };
    std::vector<GrpResult> gres;
    bool all_rms_ok = true;
    size_t gi = 0;
    while(gi < uniq_ts.size()) {
        size_t gj = gi + 1;
        while(gj < uniq_ts.size() &&
              uniq_ts[gj].cls == uniq_ts[gi].cls &&
              uniq_ts[gj].s_idx == uniq_ts[gi].s_idx &&
              uniq_ts[gj].pub_gen == uniq_ts[gi].pub_gen &&
              uniq_ts[gj].stratum == uniq_ts[gi].stratum) {gj++;}

        /* Preserve original globally deduplicated reservoir size as denominator (never shrink on snapshot loss!). */
        int orig_n = (int)(gj - gi);
        for(const auto &eh : exp_hdrs) {
            if(eh.cls == uniq_ts[gi].cls && eh.s_idx == uniq_ts[gi].s_idx &&
               eh.pub_gen == uniq_ts[gi].pub_gen && eh.stratum == uniq_ts[gi].stratum) {
                orig_n = std::max(orig_n, (int)eh.orig_reservoir_n);
                break;
            }
        }
        const int distinct_sat16 = std::min(16, orig_n);
        double loc_e[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        for(size_t m = gi; m < gj; ++m) {
            const WsAuditSample &s = uniq_ts[m].samp;
            auto it = std::lower_bound(all_ids.begin(), all_ids.end(), s.key, ws_ident_less);
            if(it == all_ids.end() || !ws_ident_eq(*it, s.key)) {continue;}
            const int i = id_to_pidx[(size_t)(it - all_ids.begin())];
            if(i < 0) {continue;}
            double ddx = (double)P[i].Pos[0] - s.pos[0];
            double ddy = (double)P[i].Pos[1] - s.pos[1];
            double ddz = (double)P[i].Pos[2] - s.pos[2];
            NEAREST_XYZ(ddx, ddy, ddz, -1);
            const double inv_h = 1.0 / DMAX(s.h_scale, 1.0e-30);
            const double inv_v = 1.0 / DMAX(s.v_scale, 1.0e-30);
            loc_e[0] += (ddx*ddx + ddy*ddy + ddz*ddz) * inv_h * inv_h;
            double dv2 = 0.0;
            for(int d = 0; d < 3; ++d) {
                const double dv = (double)P[i].Vel[d] - s.vel[d];
                dv2 += dv * dv;
            }
            loc_e[1] += dv2 * inv_v * inv_v;
            loc_e[2] += 1.0;
            if(s.has_cell && P[i].Type == 0 && CellP != nullptr && i < N_gas && s.u_int > 0.0) {
                const double du = ((double)CellP[i].InternalEnergy - s.u_int) / DMAX(s.u_int, 1.0e-30);
                loc_e[3] += du * du;
                loc_e[4] += 1.0;
            }
        }
        double glob_e[5]{};
        MPI_Allreduce(loc_e, glob_e, 5, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        const double dx_rms = (glob_e[2] > 0.0) ? sqrt(glob_e[0] / glob_e[2]) : 0.0;
        const double dv_rms = (glob_e[2] > 0.0) ? sqrt(glob_e[1] / glob_e[2]) : 0.0;
        const double du_rms = (glob_e[4] > 0.0) ? sqrt(glob_e[3] / glob_e[4]) : 0.0;
        out_max_dx = std::max(out_max_dx, dx_rms);
        out_max_dv = std::max(out_max_dv, dv_rms);
        out_max_du = std::max(out_max_du, du_rms);
        const bool rms_ok = (dx_rms <= 0.15 && dv_rms <= 0.15 && du_rms <= 0.15);
        const bool cov_ok = (glob_e[2] >= 1.0 && glob_e[2] >= (double)distinct_sat16);
        if(!rms_ok) {
            all_rms_ok = false;
            if(ThisTask == 0) {
                const int s_val = (uniq_ts[gi].s_idx >= 0 && uniq_ts[gi].s_idx < WS_NL1)
                                ? WS_L1_S_LIST[uniq_ts[gi].s_idx] : 0;
                printf("[ML_WS_STEP] l1_audit_group_fail: S=%d cls=%d st=%d gen=%llu n=%.0f/%d dx=%.3e dv=%.3e du=%.3e\n",
                       s_val, uniq_ts[gi].cls, uniq_ts[gi].stratum,
                       (unsigned long long)uniq_ts[gi].pub_gen, glob_e[2], orig_n,
                       dx_rms, dv_rms, du_rms);
                fflush(stdout);
            }
        }
        gres.push_back({uniq_ts[gi].cls, uniq_ts[gi].s_idx, uniq_ts[gi].stratum, uniq_ts[gi].pub_gen, rms_ok, cov_ok});
        gi = gj;
    }

    if(all_rms_ok) {
        for(const auto &part : aud.l1_participants) {
            bool is_ovf = false;
            for(const auto &ov : aud.l1_overflow) {
                if(ov.cls == part.cls && ov.s_idx == part.s_idx && ov.pub_gen == part.pub_gen) {is_ovf = true; break;}
            }
            if(is_ovf) {continue;}
            int n_exp_grps = 0;
            bool all_cov = true;
            for(const auto &eh : exp_hdrs) {
                if(eh.cls != part.cls || eh.s_idx != part.s_idx || eh.pub_gen != part.pub_gen) {continue;}
                n_exp_grps++;
                bool found_cov = false;
                for(const auto &gr : gres) {
                    if(gr.cls == eh.cls && gr.s_idx == eh.s_idx &&
                       gr.pub_gen == eh.pub_gen && gr.stratum == eh.stratum) {
                        found_cov = gr.cov_ok;
                        break;
                    }
                }
                if(!found_cov) {all_cov = false; break;}
            }
            if(n_exp_grps > 0 && all_cov) {covered_parts.push_back(part);}
        }
    }
    return all_rms_ok;
}

static void ws_l1_retire_participants(const std::vector<WsL1Participant> &parts,
                                      const std::vector<WsL1Participant> &ovf)
{
    auto retire_one = [](const WsL1Participant &p) {
        if(p.cls >= 0 && p.cls < WS_N_CLASSES && p.s_idx >= 0 && p.s_idx < WS_NL1 && p.pub_gen > 0ULL) {
            const int l1o = ws_l1_op_sub(p.regime, p.cls);
            g_wss.l1_audit_retired_gen[l1o][p.s_idx] =
                std::max(g_wss.l1_audit_retired_gen[l1o][p.s_idx], p.pub_gen);
            g_wss.l1_audit_due[l1o][p.s_idx]       = false;
            g_wss.l1_audit_suspended[l1o][p.s_idx] = false;
            g_wss.l1_cap_backoff_gap[p.s_idx]      = 0;
            g_wss.l1_next_cap_substep[p.s_idx]     = 0;
        }
    };
    for(const auto &p : parts) {retire_one(p);}
    for(const auto &p : ovf)   {retire_one(p);}
}

static void ws_l1_capture_shadow_samples_and_ledger(int chosen_s, int chosen_regime,
                                                    integertime t0, integertime dti_l1,
                                                    const uint64_t chosen_gen[WS_N_CLASSES],
                                                    const WsModeBStage *snap_opt)
{
    g_wss.l1_audits[chosen_s]++;
    g_wss.l1_force_shadow_audit_next = false;
    g_wss.l1_shadow_active      = true;
    g_wss.l1_shadow_s_idx       = chosen_s;
    g_wss.l1_shadow_regime      = chosen_regime;
    g_wss.l1_shadow_t0          = t0;
    g_wss.l1_shadow_t1          = t0 + dti_l1;
    g_wss.l1_shadow_ti_pm_close = 0;
#ifdef PMGRID
    if(All.PM_Ti_endstep == (t0 + dti_l1) && All.PM_Ti_endstep > All.PM_Ti_begstep) {
        g_wss.l1_shadow_ti_pm_close = All.PM_Ti_endstep - All.PM_Ti_begstep;
    }
#endif
    g_wss.l1_shadow_gen[0] = chosen_gen[0];
    g_wss.l1_shadow_gen[1] = chosen_gen[1];
    g_wss.l1_shadow_samples.clear();

    const size_t n_l1 = g_wss.l1_active_idx.size();
    const bool from_snap = (snap_opt != nullptr);
    long long n_coh_loc = 0;
    double m_t0_loc = 0.0, m_staged_loc = 0.0;
    int cap_ok_loc = 1;
    struct DriftKickTableView tables_sh = drift_kick_table_view_host();
    struct EosTableView eos_sh          = eos_tables_view();
    int all_act_sh[TIMEBINS];
    for(int b = 0; b < TIMEBINS; ++b) {all_act_sh[b] = 1;}
    const int n_loc_cap = std::max(1, 256 / std::max(1, NTask));
    const size_t step_s = std::max<size_t>(1, n_l1 / (size_t)n_loc_cap);
    try {
        g_wss.l1_shadow_samples.reserve((size_t)n_loc_cap);
        for(size_t a = 0; a < n_l1; ++a) {
            if(g_wss.l1_own_state[a] != WS_OWN_ACTIVE) {continue;}
            const int i = g_wss.l1_active_idx[a];
            if(i < 0 || i >= NumPart) {continue;}
            const particle_data &p0 = from_snap ? snap_opt->cohort_t0_P[a] : P[i];
            if(p0.Mass <= 0.0) {continue;}
            const bool is_gas = from_snap
                ? (a < snap_opt->cohort_has_gas.size() && snap_opt->cohort_has_gas[a] != 0)
                : (p0.Type == 0 && CellP != nullptr && i < N_gas);
            n_coh_loc++;

            /* Exact O(N_cohort) box-conservation identity for Mode B staged operator:
             * non-cohort particles are untouched by Mode B, so Delta M_box == sum_{cohort}(m_staged - m_t0). */
            double m0_i = (double)p0.Mass;
            double m1_i = (double)p0.Mass;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            if(is_gas) {
                const gas_cell_data &c0 = from_snap ? snap_opt->cohort_t0_C[a] : CellP[i];
                m0_i = (double)c0.MassTrue + (double)c0.dMass;
                particle_data pt = p0;
                gas_cell_data ct = c0;
                pt.Ti_begstep = t0;
                pt.Ti_current = t0;
                pt.dt_step    = dti_l1;
                do_the_kick_impl(0, t0, t0 + dti_l1 / 2, t0, 0, &pt, &ct,
                                 all_act_sh, &tables_sh, &eos_sh, false, nullptr, false, false);
                drift_particle_impl(0, t0 + dti_l1, &pt, &ct, &tables_sh, &eos_sh, -1);
                m1_i = (double)ct.MassTrue + (double)ct.dMass;
            }
#else
            (void)tables_sh; (void)eos_sh; (void)all_act_sh;
#endif
            m_t0_loc     += m0_i;
            m_staged_loc += m1_i;

            if((a % step_s) == 0 && (int)g_wss.l1_shadow_samples.size() < n_loc_cap) {
                WsAuditSample sm{};
                sm.key = {(uint64_t)p0.ID, (uint64_t)p0.ID_child_number,
                          (uint64_t)p0.ID_generation, (int32_t)p0.Type, 0};
                sm.has_cell = is_gas ? 1 : 0;
                sm.mass     = m1_i;
                for(int d = 0; d < 3; ++d) {
                    sm.pos[d] = g_wss.l1_y_res[a].x_tgt[d];
                    sm.vel[d] = g_wss.l1_y_res[a].v_tgt[d];
                }
                sm.u_int = is_gas ? g_wss.l1_y_res[a].u_tgt : 0.0;
#ifdef MAGNETIC
                for(int d = 0; d < 3; ++d) {sm.B_vec[d] = is_gas ? g_wss.l1_y_res[a].B_tgt[d] : 0.0;}
#endif
                const int tp = (p0.Type >= 0 && p0.Type < 6) ? p0.Type : 0;
                sm.h_scale = DMAX((double)p0.KernelRadius, DMAX(g_wss.h_med_type[tp], 1.0e-30));
                sm.v_scale = DMAX(g_wss.v_rms_type[tp], 1.0e-30);
                if(!is_gas && ws_symp_close_eligible(p0) && g_wss.l1_grav_used &&
                   a < g_wss.l1_grav_a_roll.size() && a < g_wss.l1_grav_dtk_excess.size()) {
                    sm.a_roll[0]  = g_wss.l1_grav_a_roll[a][0];
                    sm.a_roll[1]  = g_wss.l1_grav_a_roll[a][1];
                    sm.a_roll[2]  = g_wss.l1_grav_a_roll[a][2];
                    sm.dtk_excess = g_wss.l1_grav_dtk_excess[a];
                    sm.dti_sub    = (a < g_wss.l1_grav_dti_sub.size()) ? g_wss.l1_grav_dti_sub[a] : 0;
                }
                g_wss.l1_shadow_samples.push_back(sm);
            }
        }
    } catch(...) {
        cap_ok_loc = 0;
    }
    int cap_ok_all = 0;
    MPI_Allreduce(&cap_ok_loc, &cap_ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!cap_ok_all) {
        g_wss.l1_shadow_active = false;
        g_wss.l1_shadow_samples.clear();
        return;
    }
    double m_loc[2] = {m_t0_loc, m_staged_loc}, m_glob[2]{};
    MPI_Allreduce(m_loc, m_glob, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    g_wss.l1_shadow_coh_ledger_rel = (m_glob[0] > 0.0)
        ? fabs(m_glob[1] - m_glob[0]) / m_glob[0] : (fabs(m_glob[1]) > 0.0 ? 1.0 : 0.0);
    MPI_Allreduce(&n_coh_loc, &g_wss.l1_shadow_tot_cohort, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
}

static void ws_l1_before_find_timesteps(double dt_disp)
{
    g_wss.l1_ro_valid_this_step = false;
    g_wss.l1_ro_deferred_to_native = false;
    if(g_ml_whole_state_mode_param != 2) {return;}
    if(g_wss.l1_active || g_wss.modeb.staged || g_wss.parity_failed || !ws_mutually_exclusive_clear()) {return;}
    if(g_wss.macro_active && !ws_retire_woken_l0_interior()) {return;}
    if(All.Ti_Current == g_wss.l1_blocked_t0) {return;}

    const bool pure_for_deploy = !ws_any_capture_or_audit_active() && !g_wss.l1_shadow_active;
    const bool is_standalone   = !g_wss.macro_active;
    long long loc_n_raw = (long long)ActiveParticleList.size();
    long long glob_n_raw = 0;
    MPI_Allreduce(&loc_n_raw, &glob_n_raw, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if(glob_n_raw < 1) {return;}

    double snap_delta = (ThisTask == 0) ? (All.CPU_Sum[CPU_SNAPSHOT] - g_wss.cpu_snap_at_register) : 0.0;
    MPI_Bcast(&snap_delta, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    const double ml_tot_loc = g_wss.wall_ro_bins_s + g_wss.wall_prop_s + g_wss.wall_ckpt_s +
                              g_wss.wall_item1_s + g_wss.wall_restore_s + g_wss.wall_capture_s +
                              g_wss.wall_pm_track_s;
    const double exio_non_ml_loc = DMAX(0.0, (MPI_Wtime() - g_wss.t_register_wtime) - snap_delta - ml_tot_loc);
    const double steady_cap_loc = DMAX(0.0, g_wss.wall_capture_s - std::min(g_wss.wall_cap_boot_s, WS_CAP_BOOT_MAX_S));
    double cap_t_loc[3] = {g_wss.wall_l1_capture_s, exio_non_ml_loc, steady_cap_loc};
    double cap_t_glob[3]{};
    MPI_Allreduce(cap_t_loc, cap_t_glob, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    const double est_slot_cap_s = (g_wss.n_l1_cap_harvests_done > 0)
                                ? (cap_t_glob[0] / (double)g_wss.n_l1_cap_harvests_done) : 0.01;
    int n_active_l1_slots = 0;
    for(int s = 0; s < WS_NL1; ++s) {if(g_wss.l1_cap_slots[s].active) {n_active_l1_slots++;}}
#if ML_ANY_GRAVITY_ACTIVE
    ws_sync_neural_pot_published_frame();
    int pot_state_loc[2] = {0, 0}; /* [0]=ready, [1]=pending */
    uint64_t pot_ready_gen = 0ULL;
    if(g_wss.op_id[WS_OP_L1_POT] >= 0) {
        uint64_t pgen = 0, pcm = 0, ptok = 0;
        if(ml_schema_dag::get_slot_published_info(g_wss.op_id[WS_OP_L1_POT], 0, pgen, pcm, ptok) &&
           pgen > 0ULL && pcm != 0ULL &&
           g_wss.l1_pot_frame_active.valid &&
           g_wss.l1_pot_frame_active.generation == pgen) {
            pot_state_loc[0] = 1;
            pot_ready_gen = pgen;
        }
        pot_state_loc[1] = ml_schema_dag::slot_has_pending_work(g_wss.op_id[WS_OP_L1_POT], 0) ? 1 : 0;
    }
    int pot_ready_all = 0, pot_pend_all = 0;
    MPI_Allreduce(&pot_state_loc[0], &pot_ready_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    MPI_Allreduce(&pot_state_loc[1], &pot_pend_all,  1, MPI_INT, MPI_MAX,  MPI_COMM_WORLD);
#endif

    auto eval_l1_slot_cands = [&](long long n_act_check, const int *b_dom_opt,
                                  bool &out_deploy, bool &out_cap, bool &out_pot_cap) {
        out_deploy  = false;
        out_cap     = false;
        out_pot_cap = false;
        const int exp_reg = ws_l1_expected_regime(n_act_check);
        for(int s = 0; s < WS_NL1; ++s) {
            if(b_dom_opt != nullptr && b_dom_opt[s] <= 0) {continue;}
            bool slot_need_cap = false, slot_any_unpub = false, slot_any_ret = false, slot_ret_rst = false;
            for(int reg = 0; reg < WS_N_L1_REGIMES; ++reg) {
                if(reg != exp_reg && reg != 0) {continue;}
                for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
                    const int l1o = ws_l1_op_sub(reg, cls);
                    const int op  = WS_N_OPS_L0 + l1o;
                    if(g_wss.op_id[op] < 0) {continue;}
                    uint64_t pgen = 0, pcm = 0, ptok = 0;
                    const bool have = ml_schema_dag::get_slot_published_info(g_wss.op_id[op], s, pgen, pcm, ptok);
                    const bool ret  = (have && pgen > 0) ? ws_l1_slot_is_retired_sub(l1o, s, pgen) : false;
                    if(pure_for_deploy && have && pgen > 0 && pcm != 0ULL && !ret &&
                       g_wss.l1_substeps_seen >= g_wss.l1_backoff_until_substep[s]) {
                        ws_l1_sync_gen_counters_sub(l1o, s, pgen);
                        if(!g_wss.l1_audit_suspended[l1o][s] || !g_wss.macro_active || g_wss.l0_audit_forced_this_window) {
                            out_deploy = true;
                        }
                    }
                    if(reg == exp_reg && !g_wss.macro_active && !g_wss.l1_pending_audit.active && !g_wss.l1_shadow_active &&
                       n_act_check >= 1 && !g_wss.l1_cap_slots[s].active) {
                        if(ret) {
                            slot_any_ret = true;
                            if(g_wss.l1_audit_retired_gen[l1o][s] > g_wss.l1_cap_retire_retry_gen[l1o][s]) {
                                slot_ret_rst = true;
                            }
                        }
                        if(!have || pgen == 0) {slot_any_unpub = true;}
                        if(!have || pgen == 0 || pcm == 0ULL || ret) {slot_need_cap = true;}
                    }
                }
            }
            if(slot_need_cap) {
                const int l1o0 = ws_l1_op_sub(exp_reg, 0);
                const int l1o1 = ws_l1_op_sub(exp_reg, 1);
                const long long l1_rows_tot = g_wss.l1_captured_rows_submitted[l1o0][s] +
                                              g_wss.l1_captured_rows_submitted[l1o1][s];
                const bool allow_cold_boot  = !slot_any_ret && slot_any_unpub && (l1_rows_tot < 2048LL);
                const bool eff_cold_boot    = allow_cold_boot && !g_wss.l1_cap_suppressed_backoff[s];
                const bool backoff_ok       = eff_cold_boot || slot_ret_rst ||
                                              (g_wss.l1_substeps_seen >= g_wss.l1_next_cap_substep[s]);
                if(backoff_ok && ws_l1_cap_budget_allows(cap_t_glob[0], cap_t_glob[2], cap_t_glob[1],
                                                         est_slot_cap_s, n_active_l1_slots, 1, allow_cold_boot)) {
                    out_cap = true;
                }
            }
        }
#if ML_ANY_GRAVITY_ACTIVE
        if(g_wss.op_id[WS_OP_L1_POT] >= 0) {
            if(pure_for_deploy && exp_reg == 2 && pot_ready_all) {
                const int l1o0 = ws_l1_op_sub(2, 0);
                for(int s = 0; s < WS_NL1; ++s) {
                    if(b_dom_opt != nullptr && b_dom_opt[s] <= 0) {continue;}
                    if(g_wss.l1_substeps_seen < g_wss.l1_backoff_until_substep[s]) {continue;}
                    if(ws_l1_slot_is_retired_sub(l1o0, s, pot_ready_gen)) {continue;}
                    ws_l1_sync_gen_counters_sub(l1o0, s, pot_ready_gen);
                    if(!g_wss.l1_audit_suspended[l1o0][s] || !g_wss.macro_active || g_wss.l0_audit_forced_this_window) {
                        out_deploy = true;
                        break;
                    }
                }
            }
            const integertime full_dti_ref = (g_wss.l1_pot_full_dti_ceil > 0 &&
                                              g_wss.ro_top_bin <= g_wss.l1_pot_full_top_bin)
                                           ? g_wss.l1_pot_full_dti_ceil : g_wss.ro_dti_top;
            const bool defer_sub_pot = (g_wss.l1_pot_frame_active.valid &&
                                        g_wss.l1_pot_frame_active_is_full &&
                                        full_dti_ref > 0 &&
                                        g_wss.l1_pot_frame_active.ref_dti_ceil >= (int64_t)full_dti_ref);
            if((!defer_sub_pot || g_wss.l1_pot_retrain_needed) && !g_wss.macro_active && !g_wss.l1_pending_audit.active && !g_wss.l1_shadow_active &&
               n_act_check >= 2 && !pot_pend_all &&
               (!pot_ready_all || g_wss.l1_pot_retrain_needed) &&
               ws_l1_cap_budget_allows(cap_t_glob[0], cap_t_glob[2], cap_t_glob[1],
                                       est_slot_cap_s, n_active_l1_slots, 1,
                                       (g_wss.l1_pot_last_pub_gen == 0ULL))) {
                out_pot_cap = true;
            }
        }
#endif
    };

    bool pre_deploy_cand = false, pre_cap_cand = false, pre_pot_cap_cand = false;
    eval_l1_slot_cands(glob_n_raw, nullptr, pre_deploy_cand, pre_cap_cand, pre_pot_cap_cand);
    if(!pre_deploy_cand && !pre_cap_cand && !pre_pot_cap_cand) {return;}

    int b_hi = 0, b_dom = 0;
    integertime ti_next_coarse = TIMEBASE, ti_pm_nat = 0, ti_pm_ceil = TIMEBASE;
    bool pm_synced = false;
    long long n_act_glob = 0;
    long long glob_bin_cnt[TIMEBINS]{};
    if(!ws_l1_select_pivot_and_ceiling(dt_disp, b_hi, b_dom, ti_next_coarse,
                                       pm_synced, ti_pm_nat, ti_pm_ceil, n_act_glob,
                                       glob_bin_cnt)) {return;}
    if(n_act_glob < 1) {return;}

    const integertime t0 = All.Ti_Current;
    integertime ti_ceil = std::min(ti_next_coarse, ti_pm_ceil);
    if(g_wss.macro_active && g_wss.macro_t1 < ti_ceil) {ti_ceil = g_wss.macro_t1;}
    if(ti_ceil > TIMEBASE) {ti_ceil = TIMEBASE;}
    if(All.Ti_nextoutput >= 0 && ti_ceil >= All.Ti_nextoutput) {
        ti_ceil = (All.Ti_nextoutput > t0) ? (All.Ti_nextoutput - 1) : t0;
    }
    const integertime span_max = (ti_ceil > t0) ? (ti_ceil - t0) : 0;
    if(span_max <= 0) {return;}

    /* Compute eligible aligned pivot bin b_dom_s for each S in {2, 4, 8, 16, 32} BEFORE any read-only bin scan! */
    int b_dom_for_s[WS_NL1];
    for(int s = 0; s < WS_NL1; ++s) {b_dom_for_s[s] = -1;}
    bool any_s_fits = false;
    for(int s = 0; s < WS_NL1; ++s) {
        b_dom_for_s[s] = ws_l1_pick_eligible_bdom(b_hi, glob_bin_cnt, t0, span_max, WS_L1_S_LIST[s]);
        if(b_dom_for_s[s] > 0) {any_s_fits = true;}
    }
    if(!any_s_fits) {return;}

    bool any_deploy_cand  = false;
    bool any_cap_cand     = false;
    bool any_pot_cap_cand = false;
    eval_l1_slot_cands(n_act_glob, b_dom_for_s, any_deploy_cand, any_cap_cand, any_pot_cap_cand);
    if(!any_deploy_cand && !any_cap_cand && !any_pot_cap_cand) {return;}

    const bool need_pre_l1_ro = any_deploy_cand
#if ML_ANY_GRAVITY_ACTIVE
        || (any_cap_cand && !g_wss.macro_active && pot_ready_all)
#endif
        ;
    if(!need_pre_l1_ro) {
        g_wss.l1_ro_deferred_to_native = true;
        g_wss.l1_ro_dom_bin = b_dom;
        g_wss.l1_ro_dti_dom = GET_INTEGERTIME_FROM_TIMEBIN(b_dom);
        g_wss.l1_ro_ti_next_coarse = ti_next_coarse;
        return;
    }

    if(!ws_l1_run_readonly_bins(dt_disp, (!any_deploy_cand && (any_cap_cand || any_pot_cap_cand)))) {return;}
    g_wss.l1_ro_dom_bin = b_dom;
    g_wss.l1_ro_dti_dom = GET_INTEGERTIME_FROM_TIMEBIN(b_dom);
    g_wss.l1_ro_ti_next_coarse = ti_next_coarse;

    /* Snapshot pre-find_timesteps cohort state (O(N_cohort)) ONLY when Neural Potential is
     * already published & valid (needed for Regime-2 L1 capture rollout), and charge full walltime. */
    g_wss.l1_cap_t0_snap.clear();
#if ML_ANY_GRAVITY_ACTIVE
    if(any_cap_cand && !g_wss.macro_active && pot_ready_all) {
        const double t_snap0 = MPI_Wtime();
        const size_t n_ro = g_wss.l1_ro_idx.size();
        int snap_ok_loc = 1;
        try {
            auto &sn = g_wss.l1_cap_t0_snap;
            sn.t0        = t0;
            sn.pm_synced = pm_synced;
            sn.ti_pm_nat = ti_pm_nat;
            sn.idx.resize(n_ro);
            sn.bins.resize(n_ro);
            sn.P_t0.resize(n_ro);
            sn.C_t0.resize(n_ro);
            sn.has_gas.assign(n_ro, 0u);
            sn.hermite_elig.assign(n_ro, 0u);
            sn.soft_t0.resize(n_ro, 0.0);
            sn.dt_prev_phys.resize(n_ro, 0.0);
            for(size_t a = 0; a < n_ro; ++a) {
                const int i = g_wss.l1_ro_idx[a];
                sn.idx[a]  = i;
                sn.bins[a] = (a < g_wss.l1_ro_bins.size()) ? g_wss.l1_ro_bins[a] : (int)P[i].TimeBin;
                sn.P_t0[a] = P[i];
#ifdef HERMITE_INTEGRATION
                sn.hermite_elig[a] = eligible_for_hermite(i, P) ? 1u : 0u;
#endif
                sn.soft_t0[a] = (double)ForceSoftening_KernelRadius_P(i, P);
                sn.dt_prev_phys[a] = get_particle_timestep_in_physical(i, P);
                if(P[i].Type == 0 && CellP != nullptr && i < N_gas) {
                    sn.has_gas[a] = 1u;
                    sn.C_t0[a]    = CellP[i];
                }
            }
            sn.valid = true;
        } catch(...) {
            g_wss.l1_cap_t0_snap.clear();
            snap_ok_loc = 0;
        }
        int snap_ok_all = 0;
        MPI_Allreduce(&snap_ok_loc, &snap_ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!snap_ok_all) {g_wss.l1_cap_t0_snap.clear();}
        const double dt_snap = MPI_Wtime() - t_snap0;
        g_wss.wall_l1_capture_s += dt_snap;
        g_wss.wall_capture_s    += dt_snap;
    }
#endif

    /* Pure-native isolation: never admit L1 deployment while any capture or audit replay is active. */
    if(!pure_for_deploy || !any_deploy_cand) {return;}

    const int n_act = (int)g_wss.l1_ro_idx.size();
    const int exp_reg = ws_l1_expected_regime(n_act_glob);

    int chosen_s = -1;
    int chosen_regime = 0;
    int chosen_b_dom = -1;
    double chosen_w_cert = -1.0;
    uint64_t chosen_cm[WS_N_CLASSES]{};
    uint64_t chosen_gen[WS_N_CLASSES]{};
    bool chosen_reserved_audit = false;

    for(int s = WS_NL1 - 1; s >= 0; --s) {
        if(b_dom_for_s[s] <= 0) {continue;}
        if(g_wss.l1_substeps_seen < g_wss.l1_backoff_until_substep[s]) {
            g_wss.l1_backoff_skips[s]++;
            continue;
        }
        const int S = WS_L1_S_LIST[s];
        const int b_dom_s = b_dom_for_s[s];
        const integertime dti_dom_s = GET_INTEGERTIME_FROM_TIMEBIN(b_dom_s);
        const integertime dti_l1 = (integertime)S * dti_dom_s;
        const integertime t1 = t0 + dti_l1;
        const bool ok_out = (All.Ti_nextoutput < 0 || t1 < All.Ti_nextoutput) && (t1 <= TIMEBASE);
        if(!ok_out || t1 > ti_next_coarse || t1 > ti_pm_ceil) {continue;}
        if(g_wss.macro_active && (t0 <= g_wss.macro_t0 || t1 > g_wss.macro_t1)) {continue;}
        if(!ws_check_physical_step_bounds(t0, t1, dt_disp)) {continue;}

        /* Compute exact active sub-step particle-steps eliminated (strictly dti_i < dti_l1) in O(N_sub). */
        double w_loc[WS_N_CLASSES * WS_N_STRATA_L1]{}, w_glob[WS_N_CLASSES * WS_N_STRATA_L1]{};
        uint64_t req_loc[WS_N_CLASSES]{}, req_glob[WS_N_CLASSES]{};
#ifdef SUPER_TIMESTEP_DIFFUSION
        int sts_ok_loc = 1;
        long long sts_min_gti_loc = (long long)TIMEBASE;
#endif
        for(int a = 0; a < n_act; ++a) {
            const int i = g_wss.l1_ro_idx[(size_t)a];
            if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
            if(g_wss.macro_active && (size_t)i < g_wss.promoted_mask.size() &&
               g_wss.promoted_mask[(size_t)i] != WS_OWN_NONE) {continue;}
            const integertime dti_i = (g_wss.l1_ro_ti[(size_t)a] > 0) ? g_wss.l1_ro_ti[(size_t)a] : dti_dom_s;
            if(dti_i >= dti_l1) {continue;}
            const int cls = (P[i].Type == 0 && CellP != nullptr && i < N_gas) ? 1 : 0;
#ifdef SUPER_TIMESTEP_DIFFUSION
            if(cls == 1) {
                if(CellP[i].Super_Timestep_j != 0) {sts_ok_loc = 0;}
                if((long long)dti_i < sts_min_gti_loc) {sts_min_gti_loc = (long long)dti_i;}
            }
#endif
            const int jb = ws_l1_local_stratum(dti_l1, dti_i);
            req_loc[cls] |= (1ULL << jb);
            const double steps_saved = DMAX(0.0, (double)(dti_l1 / std::max<integertime>(1, dti_i)) - 1.0);
            w_loc[cls * WS_N_STRATA_L1 + jb] += steps_saved;
        }
        MPI_Allreduce(w_loc, w_glob, WS_N_CLASSES * WS_N_STRATA_L1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(req_loc, req_glob, WS_N_CLASSES, MPI_UNSIGNED_LONG_LONG, MPI_BOR, MPI_COMM_WORLD);
        bool sts_block_gas = false;
#ifdef SUPER_TIMESTEP_DIFFUSION
        int sts_ok_glob = 0;
        long long sts_min_gti_glob = 0;
        MPI_Allreduce(&sts_ok_loc, &sts_ok_glob, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        MPI_Allreduce(&sts_min_gti_loc, &sts_min_gti_glob, 1, MPI_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
        if(!sts_ok_glob || (req_glob[1] != 0ULL && (long long)dti_l1 > sts_min_gti_glob)) {sts_block_gas = true;}
#endif

        /* Check pure on-the-fly Neural Potential regime (2) first, then fallback regime 0. */
        ws_sync_neural_pot_published_frame();
        const int cand_regs[2] = {exp_reg, (exp_reg == 0) ? -1 : 0};
        uint64_t cls_cm[WS_N_CLASSES]{}, cls_gen[WS_N_CLASSES]{};
        bool any_susp_admitted = false;
        int matched_reg = -1;
        for(int ri = 0; ri < 2 && matched_reg < 0; ++ri) {
            const int reg = cand_regs[ri];
            if(reg < 0) {continue;}
            uint64_t t_cm[WS_N_CLASSES]{}, t_gen[WS_N_CLASSES]{};
            bool t_susp = false;
            for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
                if(req_glob[cls] == 0ULL || (cls == 1 && sts_block_gas)) {continue;}
                const int l1o = ws_l1_op_sub(reg, cls);
                if(reg == 2 && cls == 0) {
                    /* Collisionless gravity deploys directly from published Head::Potential (no non-symplectic MLP!). */
                    const int pot_op = WS_OP_L1_POT;
                    if(g_wss.op_id[pot_op] < 0 || !g_wss.l1_pot_frame_active.valid) {continue;}
                    uint64_t gen = 0, cm = 0, tok = 0;
                    if(!ml_schema_dag::get_slot_published_info(g_wss.op_id[pot_op], 0, gen, cm, tok) ||
                       gen == 0ULL || cm == 0ULL ||
                       g_wss.l1_pot_frame_active.generation != gen ||
                       ws_l1_slot_is_retired_sub(l1o, s, gen)) {continue;}
                    ws_l1_sync_gen_counters_sub(l1o, s, gen);
                    if(g_wss.l1_audit_suspended[l1o][s]) {
                        if(g_wss.macro_active && !g_wss.l0_audit_forced_this_window) {continue;}
                        t_susp = true;
                    }
                    t_cm[0]  = req_glob[0];
                    t_gen[0] = gen;
                    continue;
                }
                const int op  = WS_N_OPS_L0 + l1o;
                if(g_wss.op_id[op] < 0) {continue;}
                uint64_t gen = 0, cm = 0, tok = 0;
                if(!ml_schema_dag::get_slot_published_info(g_wss.op_id[op], s, gen, cm, tok) ||
                   gen == 0ULL || ws_l1_slot_is_retired_sub(l1o, s, gen)) {continue;}
                ws_l1_sync_gen_counters_sub(l1o, s, gen);
                if(g_wss.l1_audit_suspended[l1o][s]) {
                    if(g_wss.macro_active && !g_wss.l0_audit_forced_this_window) {continue;}
                    t_susp = true;
                }
                const uint64_t bits = (cm & ((1ULL << WS_N_STRATA_L1) - 1ULL)) & req_glob[cls];
                if(bits != 0ULL) {
                    t_cm[cls]  = bits;
                    t_gen[cls] = gen;
                }
            }
            if(t_cm[0] != 0ULL || t_cm[1] != 0ULL) {
                matched_reg = reg;
                cls_cm[0] = t_cm[0]; cls_cm[1] = t_cm[1];
                cls_gen[0] = t_gen[0]; cls_gen[1] = t_gen[1];
                any_susp_admitted = t_susp;
            }
        }
        if(matched_reg < 0) {continue;}

        /* Law 2 scale-free work gate: certified L1 strata must eliminate >= 50% of sub-step particle-steps. */
        double w_tot = 0.0, w_cert = 0.0;
        for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
            for(int jb = 0; jb < WS_N_STRATA_L1; ++jb) {
                const double w = w_glob[cls * WS_N_STRATA_L1 + jb];
                w_tot += w;
                if((cls_cm[cls] & (1ULL << jb)) != 0ULL) {w_cert += w;}
            }
        }
        if(!(w_tot > 0.0) || w_cert < 0.50 * w_tot) {continue;}

        /* Mode B & Mode A per-N_active-decade profitability gates (waived for reserved audit windows). */
        if(is_standalone && !any_susp_admitted) {
            const int n_bkt = ws_log10_n_bucket(n_act_glob);
            const double full_oh_s = g_wss.ema_audit_amort_s + g_wss.ema_reject_amort_s +
                                     g_wss.ema_l1_rollout_s[s];
            if(g_wss.have_substep_s_by_logN[n_bkt]) {
                const double skip_est_s = (double)(S - 1) * g_wss.ema_substep_s_by_logN[n_bkt];
                if(skip_est_s <= 2.0 * full_oh_s) {continue;}
            } else if(g_wss.last_substep_dur_s > 0.0) {
                if(full_oh_s >= 0.25 * g_wss.last_substep_dur_s) {continue;}
            }
        } else if(!is_standalone && !any_susp_admitted) {
            const int n_bkt = ws_log10_n_bucket(n_act_glob);
            if(g_wss.l1_modea_reject_cost_ema[s] > 0.0 && g_wss.have_substep_s_by_logN[n_bkt]) {
                const double skip_est_s = (double)(S - 1) * g_wss.ema_substep_s_by_logN[n_bkt];
                if(skip_est_s < 2.0 * g_wss.l1_modea_reject_cost_ema[s]) {continue;}
            }
        }

        if(matched_reg != 2 || cls_cm[1] != 0ULL) {
            if(!ws_l1_stratum_discard_gate_ok(s, (matched_reg == 2) ? 0ULL : cls_cm[0], cls_cm[1])) {continue;}
        }
        if(w_cert > chosen_w_cert) {
            chosen_s = s;
            chosen_regime = matched_reg;
            chosen_b_dom = b_dom_s;
            chosen_w_cert = w_cert;
            chosen_cm[0] = cls_cm[0];   chosen_cm[1] = cls_cm[1];
            chosen_gen[0] = cls_gen[0]; chosen_gen[1] = cls_gen[1];
            chosen_reserved_audit = any_susp_admitted;
        }
    }
    if(chosen_s < 0 || chosen_b_dom <= 0) {return;}

    /* Single-window ladder unlock: if the next larger S rung (S=8, 16, 32) fits cleanly right now,
     * has never captured yet, and budget allows, yield ONE native step so S_next captures and climbs! */
    if(is_standalone && any_cap_cand && !chosen_reserved_audit && chosen_s + 1 < WS_NL1) {
        const int s_next = chosen_s + 1;
        if(b_dom_for_s[s_next] > 0 && !g_wss.l1_cap_slots[s_next].active &&
           g_wss.l1_cap_open_attempts[s_next] == 0) {
            return;
        }
    }

    const int S = WS_L1_S_LIST[chosen_s];
    const integertime dti_dom = GET_INTEGERTIME_FROM_TIMEBIN(chosen_b_dom);
    const integertime dti_l1 = (integertime)S * dti_dom;
    int l1_bin = chosen_b_dom;
    for(int sh = S; sh > 1; sh >>= 1) {l1_bin++;}
    if(l1_bin <= 0 || l1_bin >= TIMEBINS) {return;}

    if(is_standalone) {
#ifdef PMGRID
        const bool pm_exp_t1 = (pm_synced && ti_pm_nat == dti_l1);
        if(pm_synced || pm_exp_t1) {return;}
#endif
        if(All.Ti_nextoutput >= 0 && (t0 + dti_l1) >= All.Ti_nextoutput) {
            return;
        }
        int non_coh_sub_loc = 0;
        for(int a = 0; a < n_act; ++a) {
            const int i = g_wss.l1_ro_idx[(size_t)a];
            if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
            const integertime dti_i = (g_wss.l1_ro_ti[(size_t)a] > 0) ? g_wss.l1_ro_ti[(size_t)a] : dti_dom;
            if(dti_i >= dti_l1) {continue;}
            const int cls = (P[i].Type == 0 && CellP != nullptr && i < N_gas) ? 1 : 0;
            const int jb  = ws_l1_local_stratum(dti_l1, dti_i);
            if((chosen_cm[cls] & (1ULL << jb)) == 0ULL) {non_coh_sub_loc = 1; break;}
        }
        int non_coh_sub_glob = 0;
        MPI_Allreduce(&non_coh_sub_loc, &non_coh_sub_glob, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if(non_coh_sub_glob != 0) {return;}
    }

    /* Determine if a Step B zero-rollback shadow audit is due on a standalone Mode B window. */
    bool shadow_due = false;
    if(is_standalone) {
        shadow_due = chosen_reserved_audit || g_wss.l1_force_shadow_audit_next;
        for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
            if(chosen_gen[cls] > 0ULL) {
                const int l1o = ws_l1_op_sub(chosen_regime, cls);
                ws_l1_sync_gen_counters_sub(l1o, chosen_s, chosen_gen[cls]);
                if(g_wss.l1_audit_due[l1o][chosen_s] || g_wss.l1_audit_suspended[l1o][chosen_s] ||
                   g_wss.l1_commits_since_audit[l1o][chosen_s] == 3LL ||
                   g_wss.l1_commits_since_audit[l1o][chosen_s] >= 16LL) {
                    shadow_due = true;
                }
            }
        }
    }

    g_wss.l1_attempts[chosen_s]++;

#ifdef HERMITE_INTEGRATION
    if(is_standalone) {
        /* On HERMITE_INTEGRATION builds, defer the single rollout evaluation to
         * ml_whole_state_after_hermite_opening_pass() (run.cc:540) so the rollout executes
         * ONCE on exact post-Hermite forces using the pre-assignment cohort_t0_P & dt_prev_phys! */
        int snap_ok_loc = 1;
        long long n_coh_loc = 0;
        try {
            g_wss.l1_active_idx.clear();
            g_wss.l1_own_state.clear();
            g_wss.l1_stratum_of.clear();
            g_wss.modeb.clear();
            g_wss.l1_active_idx.reserve((size_t)n_act);
            g_wss.l1_own_state.reserve((size_t)n_act);
            g_wss.l1_stratum_of.reserve((size_t)n_act);
            g_wss.modeb.cohort_t0_P.reserve((size_t)n_act);
            g_wss.modeb.cohort_t0_C.reserve((size_t)n_act);
            g_wss.modeb.cohort_soft_t0.reserve((size_t)n_act);
            g_wss.modeb.cohort_dt_prev_phys.reserve((size_t)n_act);
            g_wss.modeb.cohort_ro_bins.reserve((size_t)n_act);
            g_wss.modeb.cohort_dti.reserve((size_t)n_act);
            g_wss.modeb.cohort_has_gas.reserve((size_t)n_act);
            g_wss.modeb.cohort_hermite_elig.reserve((size_t)n_act);
            gizmo_gpu_sync_all();
            for(int a = 0; a < n_act; ++a) {
                const int i = g_wss.l1_ro_idx[(size_t)a];
                if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
#ifdef KETJU_REGULARIZATION
                if(P[i].KetjuIntegrated != 0) {continue;}
#endif
                const integertime dti_i = (g_wss.l1_ro_ti[(size_t)a] > 0) ? g_wss.l1_ro_ti[(size_t)a] : dti_dom;
                if(dti_i >= dti_l1) {continue;}
                const int cls = (P[i].Type == 0 && CellP != nullptr && i < N_gas) ? 1 : 0;
                const int jb  = ws_l1_local_stratum(dti_l1, dti_i);
                if((chosen_cm[cls] & (1ULL << jb)) == 0ULL) {continue;}
                g_wss.l1_active_idx.push_back(i);
                g_wss.l1_own_state.push_back(WS_OWN_ACTIVE);
                g_wss.l1_stratum_of.push_back((int8_t)jb);
                g_wss.modeb.cohort_t0_P.push_back(P[i]);
                g_wss.modeb.cohort_t0_C.push_back(cls ? CellP[i] : gas_cell_data{});
                g_wss.modeb.cohort_soft_t0.push_back((double)ForceSoftening_KernelRadius_P(i, P));
                g_wss.modeb.cohort_dt_prev_phys.push_back(get_particle_timestep_in_physical(i, P));
                g_wss.modeb.cohort_ro_bins.push_back((a < (int)g_wss.l1_ro_bins.size()) ? g_wss.l1_ro_bins[(size_t)a] : (int)P[i].TimeBin);
                g_wss.modeb.cohort_dti.push_back(dti_i);
                g_wss.modeb.cohort_has_gas.push_back((uint8_t)cls);
#ifdef HERMITE_INTEGRATION
                g_wss.modeb.cohort_hermite_elig.push_back(eligible_for_hermite(i, P) ? 1u : 0u);
#else
                g_wss.modeb.cohort_hermite_elig.push_back(0u);
#endif
                n_coh_loc++;
            }
        } catch(...) {
            snap_ok_loc = 0;
        }
        int snap_ok_glob = 0;
        long long n_coh_glob = 0;
        MPI_Allreduce(&snap_ok_loc, &snap_ok_glob, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        MPI_Allreduce(&n_coh_loc, &n_coh_glob, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        if(!snap_ok_glob || n_coh_glob <= 0) {
            g_wss.modeb.clear();
            ws_l1_release_context_only();
            g_wss.l1_rej_pre[chosen_s]++;
            ws_note_l1_slot_reject(chosen_s);
            return;
        }
        g_wss.modeb.staged                      = true;
        g_wss.modeb.eval_deferred_for_hermite   = true;
        g_wss.modeb.shadow_deferred_for_hermite = shadow_due;
        g_wss.modeb.s_idx                       = chosen_s;
        g_wss.modeb.S                           = S;
        g_wss.modeb.regime                      = chosen_regime;
        g_wss.modeb.l1_bin                      = l1_bin;
        g_wss.modeb.dom_bin                     = chosen_b_dom;
        g_wss.modeb.t0                          = t0;
        g_wss.modeb.t1                          = t0 + dti_l1;
        g_wss.modeb.dti_l1                      = dti_l1;
        g_wss.modeb.dti_dom                     = dti_dom;
        g_wss.modeb.pm_synced_at_t0             = pm_synced;
        g_wss.modeb.ti_pm_nat_at_t0             = ti_pm_nat;
        g_wss.modeb.pm_expected_at_t1           = (pm_synced && ti_pm_nat == dti_l1);
        g_wss.modeb.cert_mask[0]                = chosen_cm[0];
        g_wss.modeb.cert_mask[1]                = chosen_cm[1];
        g_wss.modeb.active_gen[0]               = chosen_gen[0];
        g_wss.modeb.active_gen[1]               = chosen_gen[1];
        g_wss.modeb.reserved_audit              = chosen_reserved_audit;
        return;
    }
#endif

    const double t_roll0 = MPI_Wtime();
    bool no_backoff = false;
    if(!ws_l1_eval_residuals_pre_move(chosen_s, chosen_regime, l1_bin, dti_l1, dti_dom,
                                      chosen_cm[0], chosen_cm[1], pm_synced, ti_pm_nat,
                                      nullptr, &no_backoff)) {
        g_wss.l1_rej_pre[chosen_s]++;
        if(!no_backoff) {ws_note_l1_slot_reject(chosen_s);}
        return;
    }
    {
        const double dt_r_loc = MPI_Wtime() - t_roll0;
        double dt_r_max = 0.0;
        MPI_Allreduce(&dt_r_loc, &dt_r_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        g_wss.ema_l1_rollout_s[chosen_s] = (g_wss.ema_l1_rollout_s[chosen_s] > 0.0)
            ? (0.8 * g_wss.ema_l1_rollout_s[chosen_s] + 0.2 * dt_r_max) : dt_r_max;
    }

    if(is_standalone) {
        if(shadow_due) {
            ws_l1_capture_shadow_samples_and_ledger(chosen_s, chosen_regime, t0, dti_l1, chosen_gen, nullptr);
            ws_l1_release_context_only();
            return;
        }

        /* Step A (non-audit live standalone Mode B): snapshot ONLY cohort pre-opening t0 rows
         * (O(N_cohort)) and defer promotion to run.cc:549 AFTER native find_timesteps + opening kick.
         * ZERO full-box ws_save_rollback_ckpt() call! */
        const size_t n_l1 = g_wss.l1_active_idx.size();
        int snap_ok_loc = 1;
        try {
            g_wss.modeb.clear();
            g_wss.modeb.cohort_t0_P.resize(n_l1);
            g_wss.modeb.cohort_t0_C.resize(n_l1);
            g_wss.modeb.cohort_dt_prev_phys.resize(n_l1, 0.0);
            g_wss.modeb.cohort_has_gas.assign(n_l1, 0u);
            g_wss.modeb.cohort_hermite_elig.assign(n_l1, 0u);
            gizmo_gpu_sync_all();
            for(size_t a = 0; a < n_l1; ++a) {
                const int i = g_wss.l1_active_idx[a];
                if(i >= 0 && i < NumPart) {
                    g_wss.modeb.cohort_t0_P[a] = P[i];
                    g_wss.modeb.cohort_dt_prev_phys[a] = get_particle_timestep_in_physical(i, P);
#ifdef HERMITE_INTEGRATION
                    g_wss.modeb.cohort_hermite_elig[a] = eligible_for_hermite(i, P) ? 1u : 0u;
#endif
                    if(P[i].Type == 0 && CellP != nullptr && i < N_gas) {
                        g_wss.modeb.cohort_t0_C[a] = CellP[i];
                        g_wss.modeb.cohort_has_gas[a] = 1u;
                    }
                }
            }
        } catch(...) {
            snap_ok_loc = 0;
        }
        int snap_ok_glob = 0;
        MPI_Allreduce(&snap_ok_loc, &snap_ok_glob, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!snap_ok_glob) {
            g_wss.modeb.clear();
            ws_l1_release_context_only();
            g_wss.l1_rej_pre[chosen_s]++;
            ws_note_l1_slot_reject(chosen_s);
            return;
        }
        g_wss.modeb.staged            = true;
        g_wss.modeb.s_idx             = chosen_s;
        g_wss.modeb.S                 = S;
        g_wss.modeb.regime            = chosen_regime;
        g_wss.modeb.l1_bin            = l1_bin;
        g_wss.modeb.dom_bin           = chosen_b_dom;
        g_wss.modeb.t0                = t0;
        g_wss.modeb.t1                = t0 + dti_l1;
        g_wss.modeb.dti_l1            = dti_l1;
        g_wss.modeb.dti_dom           = dti_dom;
        g_wss.modeb.pm_synced_at_t0   = pm_synced;
        g_wss.modeb.ti_pm_nat_at_t0   = ti_pm_nat;
        g_wss.modeb.pm_expected_at_t1 = (pm_synced && ti_pm_nat == dti_l1);
        g_wss.modeb.cert_mask[0]      = chosen_cm[0];
        g_wss.modeb.cert_mask[1]      = chosen_cm[1];
        g_wss.modeb.active_gen[0]     = chosen_gen[0];
        g_wss.modeb.active_gen[1]     = chosen_gen[1];
        g_wss.modeb.reserved_audit    = chosen_reserved_audit;
        return;
    }

    /* Mode A (nested inside L0): reuses L0's existing full-step checkpoint cleanly. */
    ghost_exchange_topology_stamp(&g_wss.l1_topo_decomps_t0, &g_wss.l1_topo_rearranges_t0);

    g_wss.deploy_audit_epoch++;
    ws_invalidate_all_open_captures();
    g_wss.l1_active            = true;
    g_wss.l1_is_standalone     = false;
    g_wss.l1_ckpt_serial       = g_wss.l0_ckpt_serial;
    g_wss.l1_s_idx             = chosen_s;
    g_wss.l1_S                 = S;
    g_wss.l1_bin               = l1_bin;
    g_wss.l1_dom_bin           = chosen_b_dom;
    g_wss.l1_dt_step           = dti_l1;
    g_wss.l1_dti_dom           = dti_dom;
    g_wss.l1_t0                = t0;
    g_wss.l1_t1                = t0 + dti_l1;
    g_wss.l1_pm_synced_at_t0   = pm_synced;
    g_wss.l1_ti_pm_nat_at_t0   = ti_pm_nat;
    g_wss.l1_pm_expected_at_t1 = (pm_synced && ti_pm_nat == dti_l1);
    g_wss.l1_exp_state_ready   = false;
    g_wss.l1_abort_pending     = false;
    g_wss.l1_local_mut_abort   = false;
    g_wss.l1_cert_mask[0]      = chosen_cm[0];
    g_wss.l1_cert_mask[1]      = chosen_cm[1];
    g_wss.l1_active_gen[0]     = chosen_gen[0];
    g_wss.l1_active_gen[1]     = chosen_gen[1];
    for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
        if(chosen_gen[cls] > 0ULL) {
            const int l1o = ws_l1_op_sub(chosen_regime, cls);
            g_wss.l1_last_pub_gen[l1o][chosen_s]   = chosen_gen[cls];
            g_wss.l1_last_cert_mask[l1o][chosen_s] = chosen_cm[cls];
        }
    }
    g_wss.l1_reserved_audit_this_window = chosen_reserved_audit;
    ws_sync_coexistence_overrides();
}

static void ws_l1_after_find_timesteps_native(double dt_disp)
{
    if(g_ml_whole_state_mode_param != 2 || g_wss.l1_active || g_wss.macro_active) {return;}
    if(g_wss.l1_pending_audit.active) {return;}

    if(g_wss.l1_ro_deferred_to_native) {
        g_wss.l1_ro_deferred_to_native = false;
        const double t_def0 = MPI_Wtime();
        const int n_act = (int)ActiveParticleList.size();
        g_wss.l1_ro_idx.resize((size_t)n_act);
        g_wss.l1_ro_bins.resize((size_t)n_act);
        g_wss.l1_ro_ti.resize((size_t)n_act);
        for(int a = 0; a < n_act; ++a) {
            const int i = ActiveParticleList[(size_t)a];
            g_wss.l1_ro_idx[(size_t)a] = i;
            const int tb = (i >= 0 && i < NumPart) ? (int)P[i].TimeBin : 0;
            g_wss.l1_ro_bins[(size_t)a] = tb;
            g_wss.l1_ro_ti[(size_t)a] = (tb > 0 && tb < TIMEBINS) ? GET_INTEGERTIME_FROM_TIMEBIN(tb) : 0;
        }
        g_wss.l1_ro_valid_this_step = true;
        const double dt_def = MPI_Wtime() - t_def0;
        g_wss.wall_l1_capture_s += dt_def;
        g_wss.wall_capture_s    += dt_def;
        ws_l1_open_capture_slots(dt_disp);
        return;
    }

    if(!g_wss.l1_ro_valid_this_step) {return;}

    g_wss.l1_parity_checked++;
    if(g_wss.l1_parity_checked <= 5 || (g_wss.l1_parity_checked % 32) == 0) {
        long long mis_loc = 0;
        const size_t n_act = g_wss.l1_ro_idx.size();
        for(size_t a = 0; a < n_act; ++a) {
            const int i = g_wss.l1_ro_idx[a];
            if(i >= 0 && i < NumPart && (int)P[i].TimeBin != g_wss.l1_ro_bins[a]) {mis_loc++;}
        }
        long long mis_glob = 0;
        MPI_Allreduce(&mis_loc, &mis_glob, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        g_wss.parity_mismatch_tot += mis_glob;
        if(mis_glob > 0) {
            g_wss.parity_failed = true;
            if(ThisTask == 0) {
                printf("[ML_WS_STEP] L1_PARITY_FAIL: check=%lld mismatches=%lld -- disabling macro admission.\n",
                       g_wss.l1_parity_checked, mis_glob);
                fflush(stdout);
            }
            return;
        }
    }
    ws_l1_open_capture_slots(dt_disp);
}

static inline int ws_l1_pos_get(int idx)
{
    if(idx < 0 || (size_t)idx >= g_wss.l1_pos_mark.size() || (size_t)idx >= g_wss.l1_pos_of_slot.size()) {
        return -1;
    }
    return (g_wss.l1_pos_mark[(size_t)idx] == g_wss.l1_pos_stamp) ? g_wss.l1_pos_of_slot[(size_t)idx] : -1;
}

static inline void ws_l1_pos_set(int idx, int pos)
{
    if(idx < 0 || (size_t)idx >= g_wss.l1_pos_mark.size() || (size_t)idx >= g_wss.l1_pos_of_slot.size()) {
        return;
    }
    if(pos < 0) {
        g_wss.l1_pos_mark[(size_t)idx]    = 0u;
        g_wss.l1_pos_of_slot[(size_t)idx] = -1;
    } else {
        g_wss.l1_pos_mark[(size_t)idx]    = g_wss.l1_pos_stamp;
        g_wss.l1_pos_of_slot[(size_t)idx] = pos;
    }
}

static void ws_l1_after_opening_kick(void)
{
    /* ---- Standalone Mode B Step C: post-opening gate, promotion & exact staged drift preflight ---- */
    if(g_wss.modeb.staged && All.Ti_Current == g_wss.modeb.t0) {
        const double t_start = MPI_Wtime();
        const int s       = g_wss.modeb.s_idx;
        const int l1_bin  = g_wss.modeb.l1_bin;
        const integertime t0     = g_wss.modeb.t0;
        const integertime t1     = g_wss.modeb.t1;
        const integertime dti_l1 = g_wss.modeb.dti_l1;
        const size_t n_l1 = g_wss.l1_active_idx.size();

        /* Global 6-condition MPI_LAND preflight BEFORE mutating any particle:
         * (i) P[i].TimeBin == l1_ro_bins[a], (ii) !pm_synced && !pm_expected_at_t1,
         * (iii) t1 < Ti_nextoutput, (iv) TimeBinCount[b] == 0 outside cohort for b < l1_bin,
         * (v) n_woken_glob == 0, (vi) O(N_cohort) Item-1 buffer pre-reservation succeeds. */
        int cond_loc = 1;
        if(g_wss.modeb.eval_deferred_for_hermite) {cond_loc = 0;}
#ifdef PMGRID
        if(g_wss.modeb.pm_synced_at_t0 || g_wss.modeb.pm_expected_at_t1) {cond_loc = 0;}
#endif
        if(All.Ti_nextoutput >= 0 && t1 >= All.Ti_nextoutput) {cond_loc = 0;}
#ifdef PMGRID
        if(All.PM_Ti_endstep > t0 && All.PM_Ti_endstep < t1) {cond_loc = 0;}
#endif
        const int *woken_ptr = nullptr;
        const int n_woken_loc = particles_woken_last(&woken_ptr);
        if(n_woken_loc > 0) {cond_loc = 0;}

        int coh_bin_cnt[TIMEBINS]{};
        if(cond_loc) {
            /* Verify post-find_timesteps parity on cohort AND count cohort members per bin < l1_bin. */
            const size_t n_ro = g_wss.l1_ro_idx.size();
            for(size_t a = 0; a < n_ro; ++a) {
                const int i = g_wss.l1_ro_idx[a];
                if(i < 0 || i >= NumPart) {continue;}
                const int ppos = ws_l1_pos_get(i);
                if(ppos >= 0 && (size_t)ppos < n_l1 && g_wss.l1_own_state[(size_t)ppos] == WS_OWN_ACTIVE) {
                    if((int)P[i].TimeBin != g_wss.l1_ro_bins[a]) {cond_loc = 0; break;}
                    const int b = (int)P[i].TimeBin;
                    if(b >= 0 && b < TIMEBINS) {coh_bin_cnt[b]++;}
                }
            }
        }
        if(cond_loc) {
            for(int b = 0; b < l1_bin && b < TIMEBINS; ++b) {
                if(TimeBinCount[b] > coh_bin_cnt[b]) {cond_loc = 0; break;}
            }
        }
        if(cond_loc) {
            if(!gravity_preallocate_motion_bounds()) {cond_loc = 0;}
        }
        if(cond_loc) {
            try {
                g_wss.modeb.item1_dirty_buf.clear();
                g_wss.modeb.item1_dirty_buf.reserve(n_l1);
                g_wss.modeb.staged_gas_end.resize(n_l1);
                g_wss.l1_monitor_keys.clear();
                g_wss.l1_monitor_a_roll.clear();
                g_wss.l1_monitor_keys.reserve(64);
                g_wss.l1_monitor_a_roll.reserve(64);
                g_wss.l1_symp_idx.clear();
                g_wss.l1_symp_keys.clear();
                g_wss.l1_symp_a_roll.clear();
                g_wss.l1_symp_dtk_ex.clear();
                g_wss.l1_symp_idx.reserve(n_l1);
                g_wss.l1_symp_keys.reserve(n_l1);
                g_wss.l1_symp_a_roll.reserve(n_l1);
                g_wss.l1_symp_dtk_ex.reserve(n_l1);
                g_wss.l1_symp_dti_sub.clear();
                g_wss.l1_symp_dti_sub.reserve(n_l1);
            } catch(...) {
                cond_loc = 0;
            }
        }
        int cond_all = 0;
        MPI_Allreduce(&cond_loc, &cond_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!cond_all) {
            g_wss.modeb.clear();
            ws_l1_release_context_only();
            if(s >= 0 && s < WS_NL1) {
                g_wss.l1_rej_pre[s]++;
                ws_note_l1_slot_reject(s);
            }
            const double dt_dec = MPI_Wtime() - t_start;
            g_wss.ema_reject_amort_s = 0.85 * g_wss.ema_reject_amort_s + 0.15 * dt_dec;
            return;
        }

        /* Save ONLY cohort post-opening rows AND exact TimeBin list links/bookkeeping (O(N_cohort + TIMEBINS))
         * for 100% bit-exact :549 decline without re-running assign_particle_timebin_and_step(). */
        int    orig_first_in_bin[TIMEBINS]{}, orig_last_in_bin[TIMEBINS]{};
        int    orig_bin_cnt[TIMEBINS]{}, orig_bin_cnt_gas[TIMEBINS]{};
#ifdef GALSF
        double orig_bin_sfr[TIMEBINS]{};
#endif
#ifdef SINK_PARTICLES
        double orig_sink_mass[TIMEBINS]{}, orig_sink_dyn[TIMEBINS]{}, orig_sink_mdot[TIMEBINS]{}, orig_sink_medd[TIMEBINS]{};
#endif
        for(int b = 0; b < TIMEBINS; ++b) {
            orig_first_in_bin[b] = FirstInTimeBin[b];
            orig_last_in_bin[b]  = LastInTimeBin[b];
            orig_bin_cnt[b]      = TimeBinCount[b];
            orig_bin_cnt_gas[b]  = TimeBinCountGas[b];
#ifdef GALSF
            orig_bin_sfr[b]      = TimeBinSfr[b];
#endif
#ifdef SINK_PARTICLES
            orig_sink_mass[b]    = TimeBin_Sink_mass[b];
            orig_sink_dyn[b]     = TimeBin_Sink_dynamicalmass[b];
            orig_sink_mdot[b]    = TimeBin_Sink_Mdot[b];
            orig_sink_medd[b]    = TimeBin_Sink_Medd[b];
#endif
        }
        const int orig_l1_last = (l1_bin >= 0 && l1_bin < TIMEBINS) ? LastInTimeBin[l1_bin] : -1;

        std::vector<particle_data> post_P;
        std::vector<gas_cell_data> post_C;
        std::vector<int>           orig_prev, orig_next;
        std::vector<int>           coh_idx_list;
        int prep_ok_loc = 1;
        try {
            post_P.resize(n_l1);
            post_C.resize(n_l1);
            orig_prev.assign(n_l1, -1);
            orig_next.assign(n_l1, -1);
            coh_idx_list.reserve(n_l1);
            gizmo_gpu_sync_all();
            for(size_t a = 0; a < n_l1; ++a) {
                if(g_wss.l1_own_state[a] != WS_OWN_ACTIVE) {continue;}
                const int i = g_wss.l1_active_idx[a];
                if(i < 0 || i >= NumPart) {continue;}
                post_P[a]    = P[i];
                orig_prev[a] = PrevInTimeBin[i];
                orig_next[a] = NextInTimeBin[i];
                if(g_wss.modeb.cohort_has_gas[a] && CellP != nullptr && i < N_gas) {post_C[a] = CellP[i];}
                coh_idx_list.push_back(i);
            }
        } catch(...) {
            prep_ok_loc = 0;
        }
        int prep_ok_all = 0;
        MPI_Allreduce(&prep_ok_loc, &prep_ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!prep_ok_all) {
            g_wss.modeb.clear();
            ws_l1_release_context_only();
            if(s >= 0 && s < WS_NL1) {
                g_wss.l1_rej_pre[s]++;
                ws_note_l1_slot_reject(s);
            }
            return;
        }

        /* Restore cohort t0 rows, promote via shared native assign_particle_timebin_and_step(),
         * and replay full opening-kick sequence at promoted step dti_l1/2. */
        for(size_t a = 0; a < n_l1; ++a) {
            if(g_wss.l1_own_state[a] != WS_OWN_ACTIVE) {continue;}
            const int i = g_wss.l1_active_idx[a];
            if(i < 0 || i >= NumPart) {continue;}
            const int cur_bin = (int)P[i].TimeBin;
            P[i] = g_wss.modeb.cohort_t0_P[a];
            P[i].TimeBin = (short int)cur_bin; /* keep linked-list membership synced for assign helper */
            if(g_wss.modeb.cohort_has_gas[a] && CellP != nullptr && i < N_gas) {
                CellP[i] = g_wss.modeb.cohort_t0_C[a];
            }
            assign_particle_timebin_and_step(i, l1_bin, dti_l1, 1, t0, 1);
        }
        apply_particle_opening_kick_sequence(coh_idx_list.data(), (int)coh_idx_list.size());

        /* Stage exact promoted [t0 -> t1] drift on temporary p_tmp/c_tmp copies via shared
         * drift_particle_impl() and validate EVERY Item-1 predicted-field check + exact O(N_cohort)
         * MFV mass-ledger conservation BEFORE release. */
        struct DriftKickTableView tables = drift_kick_table_view_host();
        struct EosTableView eos_tables   = eos_tables_view();
        const WsPartnerLayout &pl = g_wss.partners;
        int stage_ok_loc = 1;
        double coh_m_t0_loc = 0.0, coh_m_end_loc = 0.0;
        for(size_t a = 0; a < n_l1; ++a) {
            if(g_wss.l1_own_state[a] != WS_OWN_ACTIVE) {continue;}
            const int i = g_wss.l1_active_idx[a];
            if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
            const bool is_gas = (P[i].Type == 0 && CellP != nullptr && i < N_gas);
            WsResidual &r = g_wss.l1_y_res[a];
            particle_data p_tmp = P[i];
            p_tmp.Ti_current = t0;
            gas_cell_data c_tmp{};
            if(is_gas) {c_tmp = CellP[i];}
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            coh_m_t0_loc += is_gas
                ? ((double)g_wss.modeb.cohort_t0_C[a].MassTrue + (double)g_wss.modeb.cohort_t0_C[a].dMass)
                : (double)g_wss.modeb.cohort_t0_P[a].Mass;
#else
            coh_m_t0_loc += (double)g_wss.modeb.cohort_t0_P[a].Mass;
#endif
            drift_particle_impl(0, t1, &p_tmp, is_gas ? &c_tmp : nullptr, &tables, &eos_tables, -1);

            for(int d = 0; d < 3; ++d) {
                const double x0 = (double)P[i].Pos[d];
                const double x1 = (double)p_tmp.Pos[d];
                if(!std::isfinite(x1) || !std::isfinite(r.x_tgt[d]) || !std::isfinite(r.v_tgt[d])) {stage_ok_loc = 0; break;}
                r.x_und[d]    = x1;
                r.x_abs[d]    = fabs(x0) + fabs(x1 - x0);
                r.v_exp[d]    = (double)P[i].Vel[d];
                r.v_pm_abs[d] = 0.0;
            }
            if(!stage_ok_loc) {break;}
#ifdef PM_PLACEHIGHRESREGION
            if(((1 << P[i].Type) & (PM_PLACEHIGHRESREGION))) {
                for(int d = 0; d < 3; ++d) {
                    if(r.x_tgt[d] <= All.Xmintot[1][d] || r.x_tgt[d] >= All.Xmaxtot[1][d]) {stage_ok_loc = 0; break;}
                }
            }
            if(!stage_ok_loc) {break;}
#endif
            r.u_exp = is_gas ? (double)CellP[i].InternalEnergy : 0.0;
#ifdef MAGNETIC
            for(int d = 0; d < 3; ++d) {r.B_exp[d] = is_gas ? (double)CellP[i].B[d] : 0.0;}
#endif
            if(is_gas) {
                char *cb = reinterpret_cast<char *>(&c_tmp);
                const double u_old = (double)c_tmp.InternalEnergy;
                const double u_new = r.u_tgt;
                if(!std::isfinite(u_old) || !std::isfinite(u_new) || u_new <= All.MinEgySpec) {stage_ok_loc = 0; break;}
                const double scale_u = (u_old > 0.0) ? (u_new / u_old) : 1.0;
                double up_new = u_new;
                if(pl.has_u_pred) {up_new = (double)(*reinterpret_cast<MyFloat *>(cb + pl.off_u_pred)) * scale_u;}
                if(!std::isfinite(up_new) || up_new <= All.MinEgySpec) {stage_ok_loc = 0; break;}
                c_tmp.InternalEnergy = (MyFloat)u_new;
                if(pl.has_u_pred) {*reinterpret_cast<MyFloat *>(cb + pl.off_u_pred) = (MyFloat)up_new;}
#ifdef MAGNETIC
                for(int d = 0; d < 3; ++d) {
                    const double bl = (double)c_tmp.B[d];
                    const double bf = r.B_tgt[d];
                    if(!std::isfinite(bl) || !std::isfinite(bf)) {stage_ok_loc = 0; break;}
                    const double dB_corr = bf - bl;
                    c_tmp.B[d] = (MyFloat)bf;
                    if(pl.has_B_pred) {
                        auto *bp = reinterpret_cast<Vec3<MyFloat> *>(cb + pl.off_B_pred);
                        (*bp)[d] += (MyFloat)dB_corr;
                        if(!std::isfinite((double)(*bp)[d])) {stage_ok_loc = 0; break;}
#ifdef MHD_ALTERNATIVE_LEAPFROG_SCHEME
                        c_tmp.B[d] = (*bp)[d];
#endif
                    }
                }
                if(!stage_ok_loc) {break;}
#if defined(MHD_ALTERNATIVE_LEAPFROG_SCHEME) && defined(DIVBCLEANING_DEDNER)
                if(pl.has_phi_pred) {c_tmp.Phi = *reinterpret_cast<MyFloat *>(cb + pl.off_phi_pred);}
#endif
#endif
#if defined(RADTRANSFER) && defined(RT_EVOLVE_ENERGY)
                for(int kf = 0; kf < N_RT_FREQ_BINS; ++kf) {
                    if(!std::isfinite((double)c_tmp.Rad_E_gamma_Pred[kf]) || c_tmp.Rad_E_gamma_Pred[kf] < 0.0) {
                        stage_ok_loc = 0; break;
                    }
                }
                if(!stage_ok_loc) {break;}
#endif
                g_wss.modeb.staged_gas_end[a] = c_tmp;
            }
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            coh_m_end_loc += is_gas ? ((double)c_tmp.MassTrue + (double)c_tmp.dMass) : (double)p_tmp.Mass;
#else
            coh_m_end_loc += (double)p_tmp.Mass;
#endif
        }
        int stage_ok_all = 0;
        MPI_Allreduce(&stage_ok_loc, &stage_ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(stage_ok_all) {
            double cm_loc[2] = {coh_m_t0_loc, coh_m_end_loc}, cm_glob[2]{};
            MPI_Allreduce(cm_loc, cm_glob, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            const double coh_m_rel = (cm_glob[0] > 0.0)
                ? fabs(cm_glob[1] - cm_glob[0]) / cm_glob[0] : (fabs(cm_glob[1]) > 0.0 ? 1.0 : 0.0);
            if(coh_m_rel > 1.0e-10) {stage_ok_all = 0;}
        }
        if(!stage_ok_all) {
            /* Instant bit-exact :549 restore -- ZERO drift occurred, ZERO :583 globals mutated,
             * exact TimeBin linked-list topology & bookkeeping restored without re-running sink schedule! */
            for(int b = 0; b < TIMEBINS; ++b) {
                FirstInTimeBin[b]  = orig_first_in_bin[b];
                LastInTimeBin[b]   = orig_last_in_bin[b];
                TimeBinCount[b]    = orig_bin_cnt[b];
                TimeBinCountGas[b] = orig_bin_cnt_gas[b];
#ifdef GALSF
                TimeBinSfr[b]      = orig_bin_sfr[b];
#endif
#ifdef SINK_PARTICLES
                TimeBin_Sink_mass[b]          = orig_sink_mass[b];
                TimeBin_Sink_dynamicalmass[b] = orig_sink_dyn[b];
                TimeBin_Sink_Mdot[b]          = orig_sink_mdot[b];
                TimeBin_Sink_Medd[b]          = orig_sink_medd[b];
#endif
            }
            if(orig_l1_last >= 0 && orig_l1_last < NumPart) {
                NextInTimeBin[orig_l1_last] = -1;
            }
            for(size_t a = 0; a < n_l1; ++a) {
                if(g_wss.l1_own_state[a] != WS_OWN_ACTIVE) {continue;}
                const int i = g_wss.l1_active_idx[a];
                if(i < 0 || i >= NumPart) {continue;}
                P[i] = post_P[a];
                if(g_wss.modeb.cohort_has_gas[a] && CellP != nullptr && i < N_gas) {
                    CellP[i] = post_C[a];
                }
                const int pr = orig_prev[a];
                const int nx = orig_next[a];
                PrevInTimeBin[i] = pr;
                NextInTimeBin[i] = nx;
                if(pr >= 0 && pr < NumPart) {NextInTimeBin[pr] = i;}
                if(nx >= 0 && nx < NumPart) {PrevInTimeBin[nx] = i;}
            }
#if defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)
            host_walk_shadow_update_indices(coh_idx_list.data(), (int)coh_idx_list.size());
#endif
            if(gpu_particles_arena_valid()) {
                struct particle_data *P_ar = gpu_particles_arena_P();
                struct gas_cell_data *C_ar = gpu_particles_arena_CellP();
                const int ar_cap = gpu_particles_arena_capacity();
                if(P_ar != nullptr && P_ar != P) {
                    for(int i : coh_idx_list) {
                        if(i >= 0 && i < ar_cap && i < NumPart) {
                            P_ar[i] = P[i];
                            if(P[i].Type == 0 && C_ar != nullptr && C_ar != CellP && i < N_gas) {C_ar[i] = CellP[i];}
                        }
                    }
                    gpu_particles_arena_mark_clean_after_scatter("ws_modeb_549_decline");
                }
            }
            g_wss.modeb.clear();
            ws_l1_release_context_only();
            if(s >= 0 && s < WS_NL1) {
                g_wss.l1_rej_pre[s]++;
                ws_note_l1_slot_reject(s);
            }
            const double dt_dec = MPI_Wtime() - t_start;
            g_wss.ema_reject_amort_s = 0.85 * g_wss.ema_reject_amort_s + 0.15 * dt_dec;
            return;
        }

        /* ALL :549 preflights passed -- activate standalone Mode B window (Item-1 at :618 is now infallible!). */
        ghost_exchange_topology_stamp(&g_wss.l1_topo_decomps_t0, &g_wss.l1_topo_rearranges_t0);
        g_wss.deploy_audit_epoch++;
        ws_invalidate_all_open_captures();
        g_wss.l1_active                     = true;
        g_wss.l1_is_standalone              = true;
        g_wss.l1_ckpt_serial                = 0ULL;
        g_wss.l1_s_idx                      = g_wss.modeb.s_idx;
        g_wss.l1_S                          = g_wss.modeb.S;
        g_wss.l1_bin                        = g_wss.modeb.l1_bin;
        g_wss.l1_dom_bin                    = g_wss.modeb.dom_bin;
        g_wss.l1_dt_step                    = g_wss.modeb.dti_l1;
        g_wss.l1_dti_dom                    = g_wss.modeb.dti_dom;
        g_wss.l1_t0                         = g_wss.modeb.t0;
        g_wss.l1_t1                         = g_wss.modeb.t1;
        g_wss.l1_pm_synced_at_t0            = g_wss.modeb.pm_synced_at_t0;
        g_wss.l1_ti_pm_nat_at_t0            = g_wss.modeb.ti_pm_nat_at_t0;
        g_wss.l1_pm_expected_at_t1          = g_wss.modeb.pm_expected_at_t1;
        g_wss.l1_exp_state_ready            = true;
        g_wss.l1_abort_pending              = false;
        g_wss.l1_local_mut_abort            = false;
        g_wss.l1_cert_mask[0]               = g_wss.modeb.cert_mask[0];
        g_wss.l1_cert_mask[1]               = g_wss.modeb.cert_mask[1];
        g_wss.l1_active_gen[0]              = g_wss.modeb.active_gen[0];
        g_wss.l1_active_gen[1]              = g_wss.modeb.active_gen[1];
        g_wss.l1_reserved_audit_this_window = g_wss.modeb.reserved_audit;
        for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
            if(g_wss.l1_active_gen[cls] > 0ULL) {
                const int l1o = ws_l1_op_sub(g_wss.l1_active_regime, cls);
                g_wss.l1_last_pub_gen[l1o][s]   = g_wss.l1_active_gen[cls];
                g_wss.l1_last_cert_mask[l1o][s] = g_wss.l1_cert_mask[cls];
            }
        }
        /* Release temporary t0 snapshots while keeping staged_gas_end & pre-reserved item1_dirty_buf. */
        g_wss.modeb.cohort_t0_P.clear();
        g_wss.modeb.cohort_t0_C.clear();
        g_wss.modeb.staged = false;
        ws_sync_coexistence_overrides();
        g_wss.wall_pm_track_s += (MPI_Wtime() - t_start);
        return;
    }

    if(!g_wss.l1_active || All.Ti_Current != g_wss.l1_t0) {return;}
    if(!ws_check_topo_collective(g_wss.l1_topo_decomps_t0, g_wss.l1_topo_rearranges_t0, true)) {
        g_wss.l1_abort_pending = true; /* rank-uniform via MPI_LAND */
        return;
    }
    const double t_start = MPI_Wtime();
    gizmo_gpu_sync_all();
    struct DriftKickTableView tables = drift_kick_table_view_host();
#ifdef GR_DRIFT_REINVERTS
    struct EosTableView eos_tables   = eos_tables_view();
#endif
    const size_t n_l1 = g_wss.l1_active_idx.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n_l1 >= 1024)
#endif
    for(size_t a = 0; a < n_l1; ++a) {
        if(g_wss.l1_own_state[a] != WS_OWN_ACTIVE) {continue;}
        const int i = g_wss.l1_active_idx[a];
        if(i < 0 || i >= NumPart) {continue;}
        WsResidual &r = g_wss.l1_y_res[a];
        const bool is_gas = (P[i].Type == 0 && CellP != nullptr && i < N_gas);
        particle_data p_tmp = P[i];
        p_tmp.Ti_current = g_wss.l1_t0;
        double x1_arr[3]{};
#ifdef GR_DRIFT_REINVERTS
        gas_cell_data c_tmp{};
        if(is_gas) {c_tmp = CellP[i];}
        drift_particle_impl(0, g_wss.l1_t1, &p_tmp, is_gas ? &c_tmp : nullptr, &tables, &eos_tables, -1);
        for(int d = 0; d < 3; ++d) {x1_arr[d] = (double)p_tmp.Pos[d];}
#else
        particle_motion_prediction motion(&p_tmp, is_gas ? &CellP[i] : nullptr, 0);
        predict_particle_motion(motion, g_wss.l1_t1, &tables);
        for(int d = 0; d < 3; ++d) {x1_arr[d] = (double)motion.pos()[d];}
#endif
        for(int d = 0; d < 3; ++d) {
            const double x0 = (double)P[i].Pos[d];
            r.x_und[d]    = x1_arr[d];
            r.x_abs[d]    = fabs(x0) + fabs(x1_arr[d] - x0);
            r.v_exp[d]    = (double)P[i].Vel[d];
            r.v_pm_abs[d] = 0.0;
        }
        r.u_exp = is_gas ? (double)CellP[i].InternalEnergy : 0.0;
#ifdef MAGNETIC
        for(int d = 0; d < 3; ++d) {r.B_exp[d] = is_gas ? (double)CellP[i].B[d] : 0.0;}
#endif
    }
    g_wss.l1_exp_state_ready = true;
    g_wss.wall_pm_track_s += (MPI_Wtime() - t_start);
}

#ifdef PMGRID
static void ws_l1_on_interior_pm_kick(double dt_gravkick)
{
    if(!g_wss.l1_active || !g_wss.l1_exp_state_ready) {return;}
    if(All.Ti_Current <= g_wss.l1_t0 || All.Ti_Current >= g_wss.l1_t1) {return;}
    if(!ws_check_topo_collective(g_wss.l1_topo_decomps_t0, g_wss.l1_topo_rearranges_t0, true)) {
        g_wss.l1_abort_pending = true; /* rank-uniform via MPI_LAND */
        return;
    }
    const double t_start = MPI_Wtime();
    gizmo_gpu_sync_all();
    struct DriftKickTableView tables = drift_kick_table_view_host();
#ifdef GR_DRIFT_REINVERTS
    struct EosTableView eos_tables   = eos_tables_view();
#endif
    const size_t n_l1 = g_wss.l1_active_idx.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n_l1 >= 1024)
#endif
    for(size_t a = 0; a < n_l1; ++a) {
        if(g_wss.l1_own_state[a] != WS_OWN_ACTIVE) {continue;}
        const int i = g_wss.l1_active_idx[a];
        if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
        const bool is_gas = (P[i].Type == 0 && CellP != nullptr && i < N_gas);
        const Vec3<double> dvel = P[i].GravPM * dt_gravkick;
        particle_data p_after = P[i], p_before = p_after;
        p_before.Vel -= dvel;
        p_before.Ti_current = All.Ti_Current;
        p_after.Ti_current  = All.Ti_Current;
        double dx0 = 0.0, dx1 = 0.0, dx2 = 0.0;
#ifdef GR_DRIFT_REINVERTS
        gas_cell_data c_after{}, c_before{};
        if(is_gas) {c_after = c_before = CellP[i];}
        drift_particle_impl(0, g_wss.l1_t1, &p_before, is_gas ? &c_before : nullptr, &tables, &eos_tables, -1);
        drift_particle_impl(0, g_wss.l1_t1, &p_after,  is_gas ? &c_after  : nullptr, &tables, &eos_tables, -1);
        dx0 = (double)p_after.Pos[0] - (double)p_before.Pos[0];
        dx1 = (double)p_after.Pos[1] - (double)p_before.Pos[1];
        dx2 = (double)p_after.Pos[2] - (double)p_before.Pos[2];
#else
        particle_motion_prediction m_before(&p_before, is_gas ? &CellP[i] : nullptr, 0);
        particle_motion_prediction m_after(&p_after,   is_gas ? &CellP[i] : nullptr, 0);
        predict_particle_motion(m_before, g_wss.l1_t1, &tables);
        predict_particle_motion(m_after,  g_wss.l1_t1, &tables);
        dx0 = (double)m_after.pos()[0] - (double)m_before.pos()[0];
        dx1 = (double)m_after.pos()[1] - (double)m_before.pos()[1];
        dx2 = (double)m_after.pos()[2] - (double)m_before.pos()[2];
#endif
        NEAREST_XYZ(dx0, dx1, dx2, -1);
        const double dx_pm[3] = {dx0, dx1, dx2};
        WsResidual &r = g_wss.l1_y_res[a];
        for(int d = 0; d < 3; ++d) {
            const double dv_pm = (double)dvel[d];
            r.v_exp[d]    += dv_pm;
            r.v_pm_abs[d] += fabs(dv_pm);
            r.x_und[d]    += dx_pm[d];
            r.x_abs[d]    += fabs(dx_pm[d]);
        }
    }
    g_wss.wall_pm_track_s += (MPI_Wtime() - t_start);
}
#endif

static bool ws_l1_after_drift_apply_item1(void)
{
    if(!g_wss.l1_active || All.Ti_Current < g_wss.l1_t1) {return true;}
    const double t_start = MPI_Wtime();

    /* ---- Standalone Mode B Step D: Infallible pure-write Commit-at-Item-1 ---- */
    if(g_wss.l1_is_standalone) {
        gizmo_gpu_sync_all();
        const WsPartnerLayout &pl = g_wss.partners;
        struct EosTableView eos_tables = eos_tables_view();
        const size_t n_l1 = g_wss.l1_active_idx.size();
        const int s = g_wss.l1_s_idx;
#ifdef HERMITE_INTEGRATION
        g_wss.l1_hermite_epoch = ws_alloc_hermite_epoch();
#endif
        int need_tree_rb_loc = 0;
        int outgrown_loc = 0;
        g_wss.modeb.item1_dirty_buf.clear();
        g_wss.l1_monitor_keys.clear();
        g_wss.l1_monitor_a_roll.clear();
        g_wss.l1_symp_close_pending = false;
        g_wss.l1_symp_idx.clear();
        g_wss.l1_symp_keys.clear();
        g_wss.l1_symp_a_roll.clear();
        g_wss.l1_symp_dtk_ex.clear();
        g_wss.l1_symp_dti_sub.clear();
        /* Strictly rank-uniform across all ranks (including empty-cohort ranks) so collective
         * participation in ml_whole_state_before_closing_kick() never diverges. */
        const bool stage_symp_close = (g_wss.l1_grav_used && g_wss.l1_active_regime == 2);
        if(stage_symp_close) {
            ghost_exchange_topology_stamp(&g_wss.l1_symp_ident_epoch, &g_wss.l1_symp_gas_elig_epoch);
            g_wss.l1_symp_t0 = g_wss.l1_t0;
            g_wss.l1_symp_t1 = g_wss.l1_t1;
        }
        for(size_t a = 0; a < n_l1; ++a) {
            if(g_wss.l1_own_state[a] != WS_OWN_ACTIVE) {continue;}
            const int i = g_wss.l1_active_idx[a];
            if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
            const WsResidual &r = g_wss.l1_y_res[a];
            const double xl[3] = {(double)P[i].Pos[0], (double)P[i].Pos[1], (double)P[i].Pos[2]};
            double dv_corr[3] = {0.0, 0.0, 0.0};
            for(int d = 0; d < 3; ++d) {
                const double vl = (double)P[i].Vel[d];
                dv_corr[d] = r.v_tgt[d] - vl;
                P[i].Pos[d] = (MyDouble)r.x_tgt[d];
                P[i].Vel[d] = (MyFloat)r.v_tgt[d];
                P[i].dp[d] += (double)P[i].Mass * dv_corr[d];
            }
            if(!need_tree_rb_loc) {
                if(P[i].Type == 0) {
                    need_tree_rb_loc = 1;
                } else {
                    double sx = r.x_tgt[0] - xl[0], sy = r.x_tgt[1] - xl[1], sz = r.x_tgt[2] - xl[2];
                    NEAREST_XYZ(sx, sy, sz, -1);
                    const double hi = DMAX(1.0e-12, (double)ForceSoftening_KernelRadius_P(i, P));
                    const double s2 = sx*sx + sy*sy + sz*sz;
                    if(!std::isfinite(s2) || s2 > (0.05 * hi) * (0.05 * hi)) {need_tree_rb_loc = 1;}
                }
            }
            if(position_outside_domain_extent(P[i].Pos[0], P[i].Pos[1], P[i].Pos[2],
                                              DomainCorner[0], DomainCorner[1], DomainCorner[2], DomainLen)) {
                outgrown_loc = 1;
            }
            if(P[i].Type == 0 && CellP != nullptr && i < N_gas && a < g_wss.modeb.staged_gas_end.size()) {
                const gas_cell_data &sc = g_wss.modeb.staged_gas_end[a];
                char *cb = reinterpret_cast<char *>(&CellP[i]);
                if(pl.has_vel_pred) {
                    auto *vp = reinterpret_cast<Vec3<MyFloat> *>(cb + pl.off_vel_pred);
                    for(int d = 0; d < 3; ++d) {(*vp)[d] += (MyFloat)dv_corr[d];}
                }
                /* Write the exact bit-for-bit validated :549 staged endpoint predicted fields (eliminating
                 * any 1-ULP host-vs-device FMA difference) and refresh EOS Pressure/soundspeed in O(N_cohort). */
                CellP[i].InternalEnergy = sc.InternalEnergy;
                if(pl.has_u_pred) {
                    *reinterpret_cast<MyFloat *>(cb + pl.off_u_pred) = sc.InternalEnergyPred;
                }
#ifdef MAGNETIC
                CellP[i].B = sc.B;
                if(pl.has_B_pred) {
                    *reinterpret_cast<Vec3<MyFloat> *>(cb + pl.off_B_pred) = sc.BPred;
                }
#if defined(MHD_ALTERNATIVE_LEAPFROG_SCHEME) && defined(DIVBCLEANING_DEDNER)
                if(pl.has_phi_pred) {CellP[i].Phi = sc.Phi;}
#endif
#endif
#if defined(RADTRANSFER) && defined(RT_EVOLVE_ENERGY)
                for(int kf = 0; kf < N_RT_FREQ_BINS; ++kf) {
                    CellP[i].Rad_E_gamma_Pred[kf] = sc.Rad_E_gamma_Pred[kf];
#if defined(RT_EVOLVE_FLUX)
                    CellP[i].Rad_Flux_Pred[kf] = sc.Rad_Flux_Pred[kf];
#endif
#if defined(RT_EVOLVE_INTENSITIES)
                    for(int ko = 0; ko < N_RT_INTENSITY_BINS; ++ko) {
                        CellP[i].Rad_Intensity_Pred[kf][ko] = sc.Rad_Intensity_Pred[kf][ko];
                    }
#endif
                }
#endif
                set_eos_pressure_impl(i, P, CellP, &eos_tables);
            }
#ifdef ADAPTIVE_TREEFORCE_UPDATE
            {
                const double dt_l1_phys = get_particle_timestep_in_physical(i, P);
                const double tau_check  = (double)P[i].time_since_last_treeforce + dt_l1_phys;
                if(tau_check >= (double)P[i].tdyn_step_for_treeforce * ADAPTIVE_TREEFORCE_UPDATE
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
                   || (P[i].Type == 0 && tau_check >= (double)P[i].Min_Sink_FeedbackTime)
#endif
                  ) {
                    P[i].time_since_last_treeforce = 1.0e30;
                }
            }
#endif
#ifdef HERMITE_INTEGRATION
            if(g_wss.l1_grav_used && a < g_wss.l1_grav_jerk_roll.size()) {
                for(int d = 0; d < 3; ++d) {P[i].GravJerk[d] = g_wss.l1_grav_jerk_roll[a][d];}
            }
            P[i].ml_ws_hermite_guard.guard_epoch     = g_wss.l1_hermite_epoch;
            P[i].ml_ws_hermite_guard.guard_id        = P[i].ID;
            P[i].ml_ws_hermite_guard.guard_child_num = P[i].ID_child_number;
            P[i].ml_ws_hermite_guard.guard_gen       = P[i].ID_generation;
            P[i].ml_ws_hermite_guard.guard_type      = (int32_t)P[i].Type;
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && (SINGLE_STAR_TIMESTEPPING > 0)
            if(g_wss.l1_grav_used && P[i].SuperTimestepFlag >= 2 && a < g_wss.l1_grav_com_roll.size()) {
                for(int d = 0; d < 3; ++d) {
                    P[i].COM_GravAccel[d] = (MyDouble)g_wss.l1_grav_com_roll[a][d];
                    if(a < g_wss.l1_grav_comp_dx_roll.size()) {P[i].comp_dx[d] = (MyDouble)g_wss.l1_grav_comp_dx_roll[a][d];}
                    if(a < g_wss.l1_grav_comp_dv_roll.size()) {P[i].comp_dv[d] = (MyDouble)g_wss.l1_grav_comp_dv_roll[a][d];}
                }
            }
#endif
            host_walk_shadow_update_particle(i);
            g_wss.modeb.item1_dirty_buf.push_back(i);
            if(stage_symp_close && ws_symp_close_eligible(P[i]) &&
               a < g_wss.l1_grav_a_roll.size() && a < g_wss.l1_grav_dtk_excess.size()) {
                const double dtk_ex_i = g_wss.l1_grav_dtk_excess[a];
                if(dtk_ex_i != 0.0 && std::isfinite(dtk_ex_i)) {
                    g_wss.l1_symp_idx.push_back(i);
                    g_wss.l1_symp_keys.push_back(ws_make_symp_key(P[i]));
                    g_wss.l1_symp_a_roll.push_back(g_wss.l1_grav_a_roll[a]);
                    g_wss.l1_symp_dtk_ex.push_back(dtk_ex_i);
                    g_wss.l1_symp_dti_sub.push_back((a < g_wss.l1_grav_dti_sub.size()) ? g_wss.l1_grav_dti_sub[a] : 0);
                }
            }
            const size_t mon_cap_loc = (size_t)std::max(1, 64 / std::max(1, NTask));
            if(g_wss.l1_monitor_keys.size() < mon_cap_loc) {
                WsIdentKey mk{(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number,
                              (uint64_t)P[i].ID_generation, (int32_t)P[i].Type, 0};
                g_wss.l1_monitor_keys.push_back(mk);
                if(g_wss.l1_grav_used && a < g_wss.l1_grav_a_roll.size()) {
                    g_wss.l1_monitor_a_roll.push_back(g_wss.l1_grav_a_roll[a]);
                } else {
                    g_wss.l1_monitor_a_roll.push_back(Vec3<double>{(double)P[i].GravAccel[0],
                                                                   (double)P[i].GravAccel[1],
                                                                   (double)P[i].GravAccel[2]});
                }
            }
        }
        if(outgrown_loc) {DomainExtentOutgrownLocal = 1;}

        int need_tree_rb_glob = 0;
        MPI_Allreduce(&need_tree_rb_loc, &need_tree_rb_glob, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        g_wss.last_item1_needs_tree_rebuild = (need_tree_rb_glob != 0);
        if(!g_wss.modeb.item1_dirty_buf.empty()) {
            const int *dptr = g_wss.modeb.item1_dirty_buf.data();
            const int  dcnt = (int)g_wss.modeb.item1_dirty_buf.size();
            gizmo_mark_position_dirty_indices(dptr, dcnt);
            gizmo_mark_kernel_radius_dirty_indices(dptr, dcnt);
            if(!g_wss.last_item1_needs_tree_rebuild) {
                gravity_note_set_positions(dptr, dcnt);
                gizmo_motion_bound_raise(dptr, dcnt);
            }
        }
        if(!g_wss.last_item1_needs_tree_rebuild) {
            gravity_flush_pending_motion_bounds();
        }
        source_reach_map_drop();
        gpu_sidx_notify_owned_changed();
        gpu_particles_arena_invalidate();

        /* Commit standalone Mode B immediately at Item-1: clear l1_active so post-force SF/sink/grain
         * writes execute as native physics on committed state, and arm Step E post-force drift monitor. */
        if(s >= 0 && s < WS_NL1) {
            g_wss.l1_commits_standalone[s]++;
            g_wss.l1_consec_rejects[s] = 0;
            g_wss.l1_backoff_until_substep[s] = 0;
            for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
                if(g_wss.l1_active_gen[cls] > 0ULL) {
                    const int l1o = ws_l1_op_sub(g_wss.l1_active_regime, cls);
                    ws_l1_sync_gen_counters_sub(l1o, s, g_wss.l1_active_gen[cls]);
                    g_wss.l1_commits_since_audit[l1o][s]++;
                    const long long audit_due_thr =
                        (WS_L1_S_LIST[s] >= 16 && g_wss.l1_audit_signed_n[l1o][s] == 0) ? 1LL : 16LL;
                    if(g_wss.l1_commits_since_audit[l1o][s] >= audit_due_thr) {g_wss.l1_audit_due[l1o][s] = true;}
                    if(g_wss.l1_commits_since_audit[l1o][s] >= 32LL) {g_wss.l1_audit_suspended[l1o][s] = true;}
                }
            }
        }
        g_wss.l1_committed_monitor_pending = true;
        g_wss.l1_symp_close_pending        = stage_symp_close;
        g_wss.l1_monitor_s_idx             = s;
        g_wss.l1_monitor_regime            = g_wss.l1_active_regime;
        g_wss.l1_monitor_gen[0]            = g_wss.l1_active_gen[0];
        g_wss.l1_monitor_gen[1]            = g_wss.l1_active_gen[1];
        g_wss.modeb.clear();
        ws_l1_release_context_only();
        ws_sync_coexistence_overrides();
        g_wss.l1_substeps_seen++;
        g_wss.wall_item1_s += (MPI_Wtime() - t_start);
        return true;
    }

    int ok_loc = (!g_wss.l1_abort_pending &&
                  All.Ti_Current == g_wss.l1_t1 &&
                  ws_check_topo_collective(g_wss.l1_topo_decomps_t0, g_wss.l1_topo_rearranges_t0)) ? 1 : 0;
#ifdef PMGRID
    if(g_wss.l1_pm_expected_at_t1 && All.PM_Ti_endstep != g_wss.l1_t1) {ok_loc = 0;}
#endif
    int ok_pre = 0;
    MPI_Allreduce(&ok_loc, &ok_pre, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

    std::vector<int> dirty_idx;
    int need_tree_rb_loc = 0;
    if(ok_pre) {
        gizmo_gpu_sync_all();
        const WsPartnerLayout &pl = g_wss.partners;
        const double v_rel_tol = 64.0 * std::numeric_limits<double>::epsilon();
        const size_t n_l1 = g_wss.l1_active_idx.size();
#ifdef HERMITE_INTEGRATION
        g_wss.l1_hermite_epoch = ws_alloc_hermite_epoch();
#endif
        int loop_ok = 1;
        int outgrown_loc = 0;
        long long ext_comp_loc = 0;
        dirty_idx.reserve(n_l1);
        for(size_t a = 0; a < n_l1; ++a) {
            if(g_wss.l1_own_state[a] != WS_OWN_ACTIVE) {continue;}
            const int i = g_wss.l1_active_idx[a];
            if(i < 0 || i >= NumPart || P[i].Mass <= 0.0 || P[i].TimeBin != g_wss.l1_bin || P[i].Ti_begstep != g_wss.l1_t0) {
                g_wss.l1_own_state[a] = WS_OWN_RETIRED;
                continue;
            }
#ifdef KETJU_REGULARIZATION
            if(P[i].KetjuIntegrated != 0) {g_wss.l1_own_state[a] = WS_OWN_RETIRED; continue;}
#endif
            const WsResidual &r = g_wss.l1_y_res[a];
            bool row_ok = true, any_ext = false;
            const double xl[3] = {(double)P[i].Pos[0], (double)P[i].Pos[1], (double)P[i].Pos[2]};
            if(!std::isfinite(xl[0]) || !std::isfinite(xl[1]) || !std::isfinite(xl[2])) {loop_ok = 0; break;}
            double dx_ext[3] = {0.0, 0.0, 0.0};
            if(g_wss.l1_exp_state_ready) {
                double ddx = xl[0] - r.x_und[0], ddy = xl[1] - r.x_und[1], ddz = xl[2] - r.x_und[2];
                NEAREST_XYZ(ddx, ddy, ddz, -1);
                const double dr[3] = {ddx, ddy, ddz};
                for(int d = 0; d < 3; ++d) {
                    const double xs = std::max(std::max(fabs(xl[d]), fabs(r.x_und[d])), r.x_abs[d]);
                    if(fabs(dr[d]) > v_rel_tol * xs) {dx_ext[d] = dr[d]; any_ext = true;}
                }
            }
            double dv_corr[3] = {0.0, 0.0, 0.0};
            double xf_arr[3] = {0.0, 0.0, 0.0};
            for(int d = 0; d < 3; ++d) {
                const double vl = (double)P[i].Vel[d];
                if(!std::isfinite(vl) || !std::isfinite(r.x_tgt[d]) || !std::isfinite(r.v_tgt[d])) {row_ok = false; break;}
                double dv_ext = 0.0;
                if(g_wss.l1_exp_state_ready) {
                    const bool vc = (r.v_pm_abs[d] == 0.0)
                        ? (vl != r.v_exp[d])
                        : (fabs(vl - r.v_exp[d]) > v_rel_tol * std::max(std::max(fabs(vl), fabs(r.v_exp[d])), r.v_pm_abs[d]));
                    if(vc) {dv_ext = vl - r.v_exp[d]; any_ext = true;}
                }
                const double xf = r.x_tgt[d] + dx_ext[d];
                const double vf = r.v_tgt[d] + dv_ext;
                if(!std::isfinite(xf) || !std::isfinite(vf)) {row_ok = false; break;}
                dv_corr[d] = vf - vl;
                xf_arr[d]  = xf;
                P[i].Pos[d] = (MyDouble)xf;
                P[i].Vel[d] = (MyFloat)vf;
                P[i].dp[d] += (double)P[i].Mass * dv_corr[d];
            }
            if(!row_ok) {loop_ok = 0; break;}
            if(!need_tree_rb_loc) {
                if(P[i].Type == 0) {
                    need_tree_rb_loc = 1;
                } else {
                    double sx = xf_arr[0] - xl[0], sy = xf_arr[1] - xl[1], sz = xf_arr[2] - xl[2];
                    NEAREST_XYZ(sx, sy, sz, -1);
                    const double hi = DMAX(1.0e-12, (double)ForceSoftening_KernelRadius_P(i, P));
                    const double s2 = sx*sx + sy*sy + sz*sz;
                    /* Require full tree rebuild if displacement exceeds 5% of softening (keeping
                     * standing-tree monopole moments accurate well below BH opening angle). */
                    if(!std::isfinite(s2) || s2 > (0.05 * hi) * (0.05 * hi)) {need_tree_rb_loc = 1;}
                }
            }
            if(position_outside_domain_extent(P[i].Pos[0], P[i].Pos[1], P[i].Pos[2],
                                              DomainCorner[0], DomainCorner[1], DomainCorner[2], DomainLen)) {
                outgrown_loc = 1;
            }
            if(P[i].Type == 0 && CellP != nullptr && i < N_gas) {
                char *cb = reinterpret_cast<char *>(&CellP[i]);
                if(pl.has_vel_pred) {
                    auto *vp = reinterpret_cast<Vec3<MyFloat> *>(cb + pl.off_vel_pred);
                    for(int d = 0; d < 3; ++d) {(*vp)[d] += (MyFloat)dv_corr[d];}
                }
                const double u_old = (double)CellP[i].InternalEnergy;
                if(!std::isfinite(u_old)) {loop_ok = 0; break;}
                double u_new = r.u_tgt;
                bool u_ext_floor = false;
                if(g_wss.l1_exp_state_ready && (u_old != r.u_exp)) {
                    u_new = r.u_tgt + (u_old - r.u_exp);
                    if(u_new <= All.MinEgySpec && u_old >= All.MinEgySpec) {u_new = u_old; u_ext_floor = true;}
                    any_ext = true;
                }
                const double scale_u = (u_old > 0.0) ? (u_new / u_old) : 1.0;
                double up_new = u_new;
                if(pl.has_u_pred) {up_new = (double)(*reinterpret_cast<MyFloat *>(cb + pl.off_u_pred)) * scale_u;}
                const bool u_bad = u_ext_floor
                    ? (!std::isfinite(u_new) || !std::isfinite(up_new) || u_new < All.MinEgySpec || up_new < All.MinEgySpec)
                    : (!std::isfinite(u_new) || !std::isfinite(up_new) || u_new <= All.MinEgySpec || up_new <= All.MinEgySpec);
                if(u_bad) {loop_ok = 0; break;}
                CellP[i].InternalEnergy = (MyFloat)u_new;
                if(pl.has_u_pred) {*reinterpret_cast<MyFloat *>(cb + pl.off_u_pred) = (MyFloat)up_new;}
#ifdef MAGNETIC
                double dB_corr[3] = {0.0, 0.0, 0.0};
                for(int d = 0; d < 3; ++d) {
                    const double bl = (double)CellP[i].B[d];
                    if(!std::isfinite(bl) || !std::isfinite(r.B_tgt[d])) {row_ok = false; break;}
                    double bf = r.B_tgt[d];
#ifndef MHD_ALTERNATIVE_LEAPFROG_SCHEME
                    if(g_wss.l1_exp_state_ready && (bl != r.B_exp[d])) {bf = r.B_tgt[d] + (bl - r.B_exp[d]); any_ext = true;}
#endif
                    if(!std::isfinite(bf)) {row_ok = false; break;}
                    dB_corr[d] = bf - bl;
                    CellP[i].B[d] = (MyFloat)bf;
                }
                if(!row_ok) {loop_ok = 0; break;}
                if(pl.has_B_pred) {
                    auto *bp = reinterpret_cast<Vec3<MyFloat> *>(cb + pl.off_B_pred);
                    for(int d = 0; d < 3; ++d) {
                        (*bp)[d] += (MyFloat)dB_corr[d];
#ifdef MHD_ALTERNATIVE_LEAPFROG_SCHEME
                        CellP[i].B[d] = (*bp)[d];
#endif
                    }
                }
#if defined(MHD_ALTERNATIVE_LEAPFROG_SCHEME) && defined(DIVBCLEANING_DEDNER)
                if(pl.has_phi_pred) {CellP[i].Phi = *reinterpret_cast<MyFloat *>(cb + pl.off_phi_pred);}
#endif
#endif
            }
#ifdef ADAPTIVE_TREEFORCE_UPDATE
            /* Exact pre-force eligibility check BEFORE endpoint gravity (zero double-counting). */
            {
                const double dt_l1_phys = get_particle_timestep_in_physical(i, P);
                const double tau_check  = (double)P[i].time_since_last_treeforce + dt_l1_phys;
                if(tau_check >= (double)P[i].tdyn_step_for_treeforce * ADAPTIVE_TREEFORCE_UPDATE
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
                   || (P[i].Type == 0 && tau_check >= (double)P[i].Min_Sink_FeedbackTime)
#endif
                  ) {
                    P[i].time_since_last_treeforce = 1.0e30;
                }
            }
#endif
#ifdef HERMITE_INTEGRATION
            P[i].ml_ws_hermite_guard.guard_epoch     = g_wss.l1_hermite_epoch;
            P[i].ml_ws_hermite_guard.guard_id        = P[i].ID;
            P[i].ml_ws_hermite_guard.guard_child_num = P[i].ID_child_number;
            P[i].ml_ws_hermite_guard.guard_gen       = P[i].ID_generation;
            P[i].ml_ws_hermite_guard.guard_type      = (int32_t)P[i].Type;
#endif
#ifdef PM_PLACEHIGHRESREGION
            if(((1 << P[i].Type) & (PM_PLACEHIGHRESREGION))) {
                for(int d = 0; d < 3; ++d) {
                    if(P[i].Pos[d] <= All.Xmintot[1][d] || P[i].Pos[d] >= All.Xmaxtot[1][d]) {loop_ok = 0; break;}
                }
            }
#endif
            host_walk_shadow_update_particle(i);
            dirty_idx.push_back(i);
            if(any_ext) {ext_comp_loc++;}
        }
        if(outgrown_loc) {DomainExtentOutgrownLocal = 1;}
        if(!loop_ok) {ok_pre = 0;}
        g_wss.n_item1_ext_comp_tot += ext_comp_loc;
    }

    int ok_all = 0;
    MPI_Allreduce(&ok_pre, &ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    g_wss.wall_item1_s += (MPI_Wtime() - t_start);
    if(!ok_all) {
        if(g_wss.l1_s_idx >= 0 && g_wss.l1_s_idx < WS_NL1) {
            g_wss.l1_rej_item1[g_wss.l1_s_idx]++;
            ws_note_l1_slot_reject(g_wss.l1_s_idx);
        }
        if(!ws_restore_rollback_ckpt(g_wss.l1_ckpt_serial)) {
            gizmo_request_controlled_stop(90001099, "ml_whole_state_step: rollback ckpt restore failed", __FILE__, __LINE__, __FUNCTION__);
        }
        return false;
    }
    int need_tree_rb_glob = 0;
    MPI_Allreduce(&need_tree_rb_loc, &need_tree_rb_glob, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    const bool l0_end_too = (g_wss.macro_active && All.Ti_Current >= g_wss.macro_t1);
    g_wss.last_item1_needs_tree_rebuild = (need_tree_rb_glob != 0 || l0_end_too);
    /* Record migration-invariant identity provenance BEFORE endpoint domain_Decomposition can reorder P[]. */
    g_wss.l1_endpoint_prov.clear();
    ws_l1_record_provenance(g_wss.l1_endpoint_prov);
    if(!dirty_idx.empty()) {
        gizmo_mark_position_dirty_indices(dirty_idx.data(), (int)dirty_idx.size());
        if(!g_wss.last_item1_needs_tree_rebuild) {
            /* Expand ancestor node boxes to hold the new positions & queue remote top-leaf bounds
             * before raising velocity bounds and flushing across ranks (matches sfr_collect_gas.cc). */
            gravity_note_set_positions(dirty_idx.data(), (int)dirty_idx.size());
            gizmo_motion_bound_raise(dirty_idx.data(), (int)dirty_idx.size());
        }
    }
    if(!g_wss.last_item1_needs_tree_rebuild) {
        gravity_flush_pending_motion_bounds();
    }
    source_reach_map_drop();
    gpu_sidx_notify_owned_changed();
    gpu_particles_arena_invalidate();
    return true;
}

static void ws_emit_summary(const char *tag)
{
    int mpi_init = 0, mpi_fin = 0;
    MPI_Initialized(&mpi_init);
    MPI_Finalized(&mpi_fin);
    if(!mpi_init || mpi_fin) {return;}

    double loc_w[10] = {g_wss.wall_ro_bins_s, g_wss.wall_prop_s, g_wss.wall_ckpt_s,
                        g_wss.wall_item1_s, g_wss.wall_restore_s, g_wss.wall_capture_s,
                        g_wss.wall_prop_ext_s, g_wss.wall_prop_gpu_s, g_wss.wall_prop_base_s,
                        g_wss.wall_pm_track_s};
    double max_w[10]{};
    MPI_Allreduce(loc_w, max_w, 10, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    long long loc_ok[WS_NK_ALL]{}, loc_dis[WS_NK_ALL]{};
    for(int k = 0; k < WS_NK_ALL; ++k) {
        for(int st = 0; st < WS_N_STRATA; ++st) {
            loc_ok[k]  += g_wss.preimage_ok_stratum[k][st];
            loc_dis[k] += g_wss.preimage_discard_stratum[k][st];
        }
    }
    long long glob_ok[WS_NK_ALL]{}, glob_dis[WS_NK_ALL]{};
    MPI_Allreduce(loc_ok,  glob_ok,  WS_NK_ALL, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(loc_dis, glob_dis, WS_NK_ALL, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

    if(g_ml_whole_state_mode_param == 2) {
        for(int op = 0; op < WS_N_OPS_L0; ++op) {
            if(g_wss.op_id[op] < 0) {continue;}
            for(int k = 0; k < WS_NK_ALL; ++k) {
                const int sl = ws_op_slot_for_k(op, k);
                if(sl < 0) {continue;}
                uint64_t gen = 0, cm = 0, tok = 0;
                if(ml_schema_dag::get_slot_published_info(g_wss.op_id[op], sl, gen, cm, tok)) {
                    g_wss.last_pub_gen[op][k]   = gen;
                    g_wss.last_cert_mask[op][k] = cm;
                }
            }
        }
        for(int l1o = 0; l1o < WS_N_OPS_L1; ++l1o) {
            const int op = WS_N_OPS_L0 + l1o;
            if(g_wss.op_id[op] < 0) {continue;}
            for(int s = 0; s < WS_NL1; ++s) {
                uint64_t gen = 0, cm = 0, tok = 0;
                if(ml_schema_dag::get_slot_published_info(g_wss.op_id[op], s, gen, cm, tok)) {
                    g_wss.l1_last_pub_gen[l1o][s]   = gen;
                    g_wss.l1_last_cert_mask[l1o][s] = cm;
                }
            }
        }
        if(g_wss.op_id[WS_OP_L1_POT] >= 0) {
            uint64_t gen = 0, cm = 0, tok = 0;
            if(ml_schema_dag::get_slot_published_info(g_wss.op_id[WS_OP_L1_POT], 0, gen, cm, tok)) {
                g_wss.l1_pot_last_pub_gen = gen;
            }
        }
    }

    long long loc_l1_ok[WS_NL1]{}, loc_l1_dis[WS_NL1]{};
    for(int s = 0; s < WS_NL1; ++s) {
        for(int st = 0; st < WS_N_CLASSES * WS_N_STRATA_L1; ++st) {
            loc_l1_ok[s]  += g_wss.l1_preimage_ok[s][st];
            loc_l1_dis[s] += g_wss.l1_preimage_dis[s][st];
        }
    }
    long long glob_l1_ok[WS_NL1]{}, glob_l1_dis[WS_NL1]{};
    MPI_Allreduce(loc_l1_ok,  glob_l1_ok,  WS_NL1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(loc_l1_dis, glob_l1_dis, WS_NL1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

    long long dem_loc[2] = {g_wss.n_ood_demoted_tot, g_wss.n_item1_ext_comp_tot};
    long long dem_glob[2]{};
    MPI_Allreduce(dem_loc, dem_glob, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

    if(ThisTask == 0) {
        printf("==================== [ML_WS_STEP] Whole-State Summary (%s, mode=%d) ====================\n",
               tag ? tag : "final", g_ml_whole_state_mode_param);
        printf("[ML_WS_STEP] readonly_bin_parity: checked_full_steps=%lld total_mismatches=%lld failed=%d ood_demoted=%lld item1_ext_comp=%lld rearrange_survivals=%lld\n",
               g_wss.parity_checked_steps, g_wss.parity_mismatch_tot, g_wss.parity_failed ? 1 : 0,
               dem_glob[0], dem_glob[1], g_wss.rearrange_clean_survivals);
        printf("[ML_WS_STEP] maxrank_overhead_s: ro_bins=%.3f prop=%.3f(ext=%.3f gpu=%.3f base=%.3f) ckpt=%.3f item1=%.3f pm_track=%.3f restore=%.3f capture=%.3f\n",
               max_w[0], max_w[1], max_w[6], max_w[7], max_w[8], max_w[2], max_w[3], max_w[9], max_w[4], max_w[5]);
#ifdef SUPER_TIMESTEP_DIFFUSION
        printf("[ML_WS_STEP] super_timestep_diffusion_skips=%lld\n", g_wss.sts_skip_cnt);
#endif
        for(int k = 0; k < WS_NK_ALL; ++k) {
            const bool is_k1 = (WS_K_LIST[k] == 1);
            const uint64_t cm_cl  = (is_k1 ? 0ULL : (g_wss.last_cert_mask[0][k] & 1ULL)) | ((g_wss.last_cert_mask[2][k] & 0x7FULL) << 1);
            const uint64_t cm_gas = (is_k1 ? 0ULL : (g_wss.last_cert_mask[1][k] & 1ULL)) | ((g_wss.last_cert_mask[3][k] & 0x7FULL) << 1);
            const uint64_t gen_cl  = is_k1 ? g_wss.last_pub_gen[2][k] : g_wss.last_pub_gen[0][k];
            const uint64_t gen_gas = is_k1 ? g_wss.last_pub_gen[3][k] : g_wss.last_pub_gen[1][k];
            printf("  K=%2d: cap_win=%lld rows(cl=%lld/%lld,g=%lld/%lld) preimg(ok=%lld dis=%lld) pub(cl=%llu/0x%llx,g=%llu/0x%llx) req(cl=0x%llx,g=0x%llx) | macro(att=%lld com=%lld rej_pre=%lld rej_it1=%lld rej_post=%lld boff=%lld defer=%lld aud=%lld pass=%lld fail=%lld drop=%lld)\n",
                   WS_K_LIST[k], g_wss.captured_windows[k],
                   g_wss.captured_rows_submitted[0][k], g_wss.captured_rows_submitted[2][k],
                   g_wss.captured_rows_submitted[1][k], g_wss.captured_rows_submitted[3][k],
                   glob_ok[k], glob_dis[k],
                   (unsigned long long)gen_cl,
                   (unsigned long long)cm_cl,
                   (unsigned long long)gen_gas,
                   (unsigned long long)cm_gas,
                   (unsigned long long)ws_class_req_mask(g_wss.last_req_strata, 0),
                   (unsigned long long)ws_class_req_mask(g_wss.last_req_strata, 1),
                   g_wss.n_macro_attempts[k], g_wss.n_macro_commits[k],
                   g_wss.n_macro_rej_pre[k], g_wss.n_macro_rej_item1[k],
                   g_wss.n_macro_rej_post[k], g_wss.backoff_skips[k],
                   g_wss.cap_defer_cnt[k],
                   g_wss.n_macro_audits[k], g_wss.audit_pass_cnt[k],
                   g_wss.audit_fail_cnt[k], g_wss.audit_drop_cnt[k]);
        }
        for(int s = 0; s < WS_NL1; ++s) {
            long long r_cl = 0, r_g = 0;
            uint64_t g_cl = 0, cm_cl = 0, g_g = 0, cm_g = 0;
            for(int reg = 0; reg < WS_N_L1_REGIMES; ++reg) {
                const int o0 = ws_l1_op_sub(reg, 0), o1 = ws_l1_op_sub(reg, 1);
                r_cl += g_wss.l1_captured_rows_submitted[o0][s];
                r_g  += g_wss.l1_captured_rows_submitted[o1][s];
                if(g_wss.l1_last_pub_gen[o0][s] > g_cl) {g_cl = g_wss.l1_last_pub_gen[o0][s]; cm_cl |= g_wss.l1_last_cert_mask[o0][s];}
                if(g_wss.l1_last_pub_gen[o1][s] > g_g)  {g_g  = g_wss.l1_last_pub_gen[o1][s]; cm_g  |= g_wss.l1_last_cert_mask[o1][s];}
            }
            printf("  L1 S=%2d: cap_win=%lld rows(cl=%lld,g=%lld) preimg(ok=%lld dis=%lld) pub(cl=%llu/0x%llx,g=%llu/0x%llx) | l1(att=%lld nest=%lld stnd=%lld rej_pre=%lld rej_it1=%lld rej_post=%lld boff=%lld aud=%lld pass=%lld fail=%lld drop=%lld)\n",
                   WS_L1_S_LIST[s], g_wss.l1_captured_windows[s],
                   r_cl, r_g, glob_l1_ok[s], glob_l1_dis[s],
                   (unsigned long long)g_cl, (unsigned long long)cm_cl,
                   (unsigned long long)g_g,  (unsigned long long)cm_g,
                   g_wss.l1_attempts[s], g_wss.l1_commits_nested[s], g_wss.l1_commits_standalone[s],
                   g_wss.l1_rej_pre[s], g_wss.l1_rej_item1[s], g_wss.l1_rej_post[s],
                   g_wss.l1_backoff_skips[s],
                   g_wss.l1_audits[s], g_wss.l1_audit_pass[s],
                   g_wss.l1_audit_fail[s], g_wss.l1_audit_drop[s]);
        }
        printf("[ML_WS_STEP] l1_modeb_gate: min_rank_frac=%.3f frac_vetos=%lld ema_ckpt=%.3fs ema_substep_rate=%.3e\n",
               g_wss.l1_modeb_min_rank_frac_seen, g_wss.l1_modeb_frac_vetos,
               g_wss.ema_ckpt_s, g_wss.ema_substep_s_per_pstep);
        printf("[ML_WS_STEP] l1_neural_pot: wins=%lld rejects(ood=%llu nonfin=%llu bdet=%llu bdef=%llu unrep=%llu uncal=%llu) da_t0=%.3e pot(rows=%lld gen=%llu frame=%d)\n",
               g_wss.l1_npot_wins,
               (unsigned long long)g_wss.l1_npot_ood_rejects,
               (unsigned long long)g_wss.l1_npot_nonfin_rejects,
               (unsigned long long)g_wss.l1_npot_bdet_rejects,
               (unsigned long long)g_wss.l1_npot_budget_defers,
               (unsigned long long)g_wss.l1_npot_unrep_defers,
               (unsigned long long)g_wss.l1_npot_uncal_defers,
               g_wss.l1_npot_da_t0_last,
               g_wss.l1_pot_rows_submitted,
               (unsigned long long)g_wss.l1_pot_last_pub_gen,
               g_wss.l1_pot_frame_active.valid ? 1 : 0);
        printf("=========================================================================================\n");
        fflush(stdout);
    }
}

} /* anonymous namespace */

#ifdef BOX_SHEARING
void ml_whole_state_record_pre_coriolis_grav(void)
{
    if(g_ml_whole_state_mode_param != 2 || g_wss.op_id[WS_OP_L1_POT] < 0) {return;}
    g_wss.pre_coriolis_grav.clear();
    g_wss.pre_coriolis_ti = All.Ti_Current;
    const size_t n_act = ActiveParticleList.size();
    g_wss.pre_coriolis_grav.reserve(n_act);
    for(size_t ii = 0; ii < n_act; ++ii) {
        const int i = ActiveParticleList[ii];
        if(i < 0 || i >= NumPart) {continue;}
        const WsIdentKey key{(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number,
                             (uint64_t)P[i].ID_generation, (int32_t)P[i].Type, 0};
        g_wss.pre_coriolis_grav.emplace_back(
            key, Vec3<double>{(double)P[i].GravAccel[0], (double)P[i].GravAccel[1], (double)P[i].GravAccel[2]});
    }
    std::sort(g_wss.pre_coriolis_grav.begin(), g_wss.pre_coriolis_grav.end(),
              [](const std::pair<WsIdentKey, Vec3<double>> &a, const std::pair<WsIdentKey, Vec3<double>> &b) {
                  return ws_ident_less(a.first, b.first);
              });
}
#endif

void ml_whole_state_step_register(void)
{
    if(g_wss.registered || g_ml_whole_state_mode_param < 2) {return;}
    g_wss.registered = true;
    g_wss.t_register_wtime = MPI_Wtime();
    g_wss.cpu_snap_at_register = (ThisTask == 0) ? All.CPU_Sum[CPU_SNAPSHOT] : 0.0;
    ws_ensure_node_comm();
    ws_init_partner_layout();
    if(g_ml_whole_state_mode_param != 2) {return;}

    const char *op_names[WS_N_OPS] = {
        "ml_ws_top_cl_d6", "ml_ws_top_gas_d6", "ml_ws_sub_cl_d6", "ml_ws_sub_gas_d6",
        "ml_ws_l1_cl_d6", "ml_ws_l1_gas_d6",
        "ml_ws_l1_gdir_cl_d6", "ml_ws_l1_gdir_gas_d6",
        "ml_ws_l1_gmult_cl_d6", "ml_ws_l1_gmult_gas_d6",
        "ml_ws_l1_pot"
    };
    for(int op = 0; op < WS_N_OPS; ++op) {
        if(op == WS_OP_L1_POT) {
#if ML_ANY_GRAVITY_ACTIVE
            ml_schema_dag::SchemaOpSpec pspec{};
            std::snprintf(pspec.name, sizeof(pspec.name), "%s", op_names[op]);
            pspec.shape_spec.input             = 3ULL;
            pspec.shape_spec.output            = 1ULL;
            pspec.shape_spec.head              = ml_schema::Head::Potential;
            pspec.shape_spec.derivative_order  = 1ULL;
            pspec.shape_spec.derivative_inputs = 3ULL;
            pspec.shape_spec.value_targets     = 0ULL;
            pspec.shape_spec.gradient_targets  = 3ULL;
            pspec.shape_spec.schema            = 290ULL;
            pspec.shape_spec.units             = 1ULL;
            pspec.shape_spec.context           = 1ULL;
            pspec.shape_spec.extra_auxiliary   = 4ULL;
            /* Targets g = a / a0 are already normalized by exact unweighted cohort RMS a0 in
             * ws_submit_live_neural_pot_samples with uniform row weights; relative-magnitude scaling
             * lives directly in the Head::Potential Huber loss without output re-standardization. */
            pspec.standardize_outputs          = false;
            /* Data-driven C-infinity MultiAsinhRadial(3->48, M=12: origin-pinned anchor 0 +
             * global centroid anchor 1 + 10 |g|^2-weighted cluster/cusp anchors) + H=48 SiLU
             * ResNet (4753 <= 5120 params, 52 <= 256 aux, 38.4 KB shmem in fast-reverse<64,8>). */
            pspec.layers = {
                {ml_schema::LayerKind::MultiAsinhRadial, ml_schema::Activation::Linear, 3ULL,  48ULL, 12ULL},
                {ml_schema::LayerKind::Dense,            ml_schema::Activation::Silu,   48ULL, 48ULL, 0ULL},
                {ml_schema::LayerKind::Residual,         ml_schema::Activation::Silu,   48ULL, 48ULL, 0ULL},
                {ml_schema::LayerKind::Dense,            ml_schema::Activation::Linear, 48ULL, 1ULL,  0ULL}
            };
            pspec.n_global_target    = (uint64_t)WS_L1_POT_N_TARGET;
            pspec.n_slots            = 1;
            pspec.n_strata           = 1;
            pspec.topology_invariant = 1;
            pspec.priority           = 9.2;
            pspec.holdout_fraction   = 0.20;
            pspec.learning_rate      = 0.005;
            pspec.weight_decay       = 0.0;
            pspec.grad_clip_norm     = 10.0;
            /* Head::Potential uses scale-free relative-magnitude Huber loss in pot_fwd_bwd_kernel
             * (|a_pred - gt| / sqrt(|gt|^2 + 0.04)), bounding extreme binary/clump outliers at 50%. */
            pspec.huber_delta        = 0.50;
            pspec.gate_tol_med       = 0.03;
            pspec.gate_tol_p95       = 0.06;
            pspec.gate_tol_max       = 1.00;
            g_wss.op_id[op] = ml_schema_dag::register_schema_operator(pspec, MPI_COMM_WORLD);
            if(g_wss.op_id[op] >= 0) {
                (void)ml_schema_dag::set_schema_slot_owner(g_wss.op_id[op], 0, (NTask > 1 ? 1 : 0));
            }
#endif
            continue;
        }
        const int  cls    = op % WS_N_CLASSES;
        const bool is_top = (op < WS_N_CLASSES);
        const bool is_l1  = (op >= WS_N_OPS_L0);
        const bool is_gdir = (op >= WS_N_OPS_L0 + 2 && op < WS_N_OPS_L0 + 4);
        const int  d_out  = (cls == 0) ? WS_OUT_DIM_CL : WS_OUT_DIM_GAS;
        const int  n_sl   = ws_op_num_slots(op);
        ml_schema_dag::SchemaOpSpec spec{};
        std::snprintf(spec.name, sizeof(spec.name), "%s", op_names[op]);
        spec.shape_spec.input         = (uint64_t)WS_IN_DIM;
        spec.shape_spec.output        = (uint64_t)d_out;
        spec.shape_spec.value_targets = (uint64_t)d_out;
        spec.shape_spec.schema        = (440ULL + (uint64_t)op) +
                                        ((uint64_t)WS_IN_DIM << 8) + ((uint64_t)d_out << 16);
        spec.shape_spec.units         = 1ULL;
        spec.shape_spec.context       = 1ULL;
        spec.standardize_outputs      = true;
        spec.layers = {
            {ml_schema::LayerKind::Affine,   ml_schema::Activation::Linear, (uint64_t)WS_IN_DIM, (uint64_t)WS_IN_DIM, 0},
            {ml_schema::LayerKind::Dense,    ml_schema::Activation::Silu,   (uint64_t)WS_IN_DIM, (uint64_t)WS_H_DIM,  0},
            {ml_schema::LayerKind::Residual, ml_schema::Activation::Silu,   (uint64_t)WS_H_DIM,  (uint64_t)WS_H_DIM,  0},
            {ml_schema::LayerKind::Residual, ml_schema::Activation::Silu,   (uint64_t)WS_H_DIM,  (uint64_t)WS_H_DIM,  0},
            {ml_schema::LayerKind::Dense,    ml_schema::Activation::Linear, (uint64_t)WS_H_DIM,  (uint64_t)d_out,     0}
        };
        spec.n_global_target       = is_top ? 16384 : (is_gdir ? 1024 : (is_l1 ? 2048 : 8192));
        spec.n_slots               = n_sl;
        spec.n_strata              = is_top ? 1 : (is_l1 ? WS_N_STRATA_L1 : (WS_N_STRATA_CLASS - 1));
        spec.topology_invariant    = 1;
        spec.priority              = is_top ? ((cls == 0) ? 8.2 : 8.0)
                                            : (is_l1 ? ((cls == 0) ? 8.5 : 8.3)
                                                     : ((cls == 0) ? 4.5 : 4.3));
        spec.holdout_fraction      = 0.20;
        spec.learning_rate         = 0.004;
        spec.weight_decay          = 0.0;
        spec.grad_clip_norm        = 10.0;
        /* Use wide Huber transition (delta=20.0) so squared-error gradients actively suppress
         * the 1-2% large-displacement tail (gate k=1 RMS <= 0.04, k=3 max <= 0.25/0.08). */
        spec.huber_delta           = 20.0;
        /* Enable per-stratum componentwise certification (tol_med > 0 && tol_p95 <= 0) with exact
         * physical asinh_s decoding so every output independently enforces RMS/bias/max. */
        spec.gate_tol_med          = 0.04;
        spec.gate_tol_p95          = 0.0;
        spec.gate_tol_max          = is_l1 ? 0.08 : 0.25;

        g_wss.op_id[op] = ml_schema_dag::register_schema_operator(spec, MPI_COMM_WORLD);
        if(g_wss.op_id[op] >= 0) {
            ml_schema_dag::OutputGateSpec gates[WS_OUT_DIM]{};
            for(int c = 0; c < d_out; ++c) {
                gates[c].scale    = 1.0;
                gates[c].asinh_s  = WS_ASINH_S;
                /* Chained L1 sub-windows execute 16-32x per enclosing L0 window, so enforce 4-5x
                 * tighter per-step RMS/bias/max gates on L1 than single-shot L0 windows! */
                /* Decouple l_disp learning conditioning from exact h_code physical certification:
                 * convert position errors back via exp(x_in[13]) = l_disp/h_code and keep original gates. */
                if(c < WS_NVEC) {gates[c].err_log_scale_col = 13;}
                if(is_l1) {
                    gates[c].tol_rms  = 0.01;
                    gates[c].tol_bias = 0.002;
                    gates[c].tol_max  = 0.08;
                } else {
                    gates[c].tol_rms  = (cls == 1 && c == 2 * WS_NVEC) ? 0.03 : 0.04;
                    gates[c].tol_bias = 0.01;
                    gates[c].tol_max  = 0.25;
                }
            }
            for(int k = 0; k < n_sl; ++k) {
                /* Distribute slot owners modulo NTask, keeping L0 primary K=2,4 on distinct ranks
                 * and prioritizing L0 (9.0/8.8) & L1 (8.5/8.3) over op_sub (4.5/4.3). */
                const int owner = (is_top ? (k * WS_N_CLASSES + cls)
                                          : (is_l1 ? ((k + 1) * WS_N_CLASSES + cls)
                                                   : (k * WS_N_CLASSES + cls + WS_N_CLASSES))) % std::max(1, NTask);
                (void)ml_schema_dag::set_schema_slot_owner(g_wss.op_id[op], k, owner);
                ml_schema_dag::set_slot_output_gates(g_wss.op_id[op], k, gates, d_out);
            }
        }
    }
}

void ml_whole_state_note_global_discrete_events(long long event_count)
{
    if(event_count > 0) {g_wss.discrete_event_epoch++;}
}

/* ============================================================================
 * O(n_moved) Rearrange & Split/Merge Sidecar Remapping Hooks:
 * Keeps promoted_mask, y_res_host, and L1 active/reverse maps aligned across
 * routine unpromoted spawns/compactions (e.g. FIRE-big Sink-Spawn) while
 * forcing collective rollback whenever any promoted (WS_OWN_ACTIVE) particle
 * is mutated, converted, or eliminated.
 * ============================================================================ */

static void ws_sync_local_mut_aborts_collective(void)
{
    if(!g_wss.macro_active && !g_wss.l1_active) {
        g_wss.macro_local_mut_abort = false;
        g_wss.l1_local_mut_abort    = false;
        return;
    }
    int loc[2] = {
        (g_wss.macro_active && g_wss.macro_local_mut_abort) ? 1 : 0,
        (g_wss.l1_active    && g_wss.l1_local_mut_abort)    ? 1 : 0
    };
    int glob[2] = {0, 0};
    MPI_Allreduce(loc, glob, 2, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(glob[0]) {g_wss.macro_abort_pending = true;}
    if(glob[1]) {g_wss.l1_abort_pending    = true;}
    g_wss.macro_local_mut_abort = false;
    g_wss.l1_local_mut_abort    = false;
}

void ml_whole_state_note_slot_mutated(int idx)
{
    if(!g_wss.macro_active && !g_wss.l1_active) {return;}
    if(idx < 0) {return;}
    if(g_wss.macro_active && (size_t)idx < g_wss.promoted_mask.size() &&
       g_wss.promoted_mask[(size_t)idx] == WS_OWN_ACTIVE) {
        g_wss.macro_local_mut_abort = true;
    }
    if(g_wss.l1_active) {
        const int pos = ws_l1_pos_get(idx);
        if(pos >= 0 && (size_t)pos < g_wss.l1_own_state.size() &&
           g_wss.l1_own_state[(size_t)pos] == WS_OWN_ACTIVE) {
            g_wss.l1_local_mut_abort = true;
        }
    }
}

void ml_whole_state_note_numpart_grown(int new_numpart)
{
    if(!g_wss.macro_active && !g_wss.l1_active) {return;}
    if(new_numpart <= 0) {return;}
    const bool need_l0 = (g_wss.macro_active && new_numpart > (int)g_wss.promoted_mask.size());
    const bool need_l1 = (g_wss.l1_active && new_numpart > (int)g_wss.l1_pos_mark.size());
    if(!need_l0 && !need_l1) {return;}
    if(kWsExecIsDevice) {
        Kokkos::DefaultExecutionSpace().fence("ws_numpart_grown");
    }
    if(need_l0) {
        const int old_sz = (int)g_wss.promoted_mask.size();
        if(!g_wss.promoted_mask.resize_preserve((size_t)new_numpart, (uint8_t)WS_OWN_NONE,
                                                g_wss.promoted_mask.is_shared())) {
            g_wss.macro_local_mut_abort = true;
        }
        if(g_wss.y_res_valid_n > 0) {
            const WsResidual r_zero{};
            if(!g_wss.y_res_host.resize_preserve((size_t)new_numpart, r_zero,
                                                 g_wss.y_res_host.is_shared())) {
                g_wss.macro_local_mut_abort = true;
            } else if(g_wss.y_res_valid_n == old_sz) {
                g_wss.y_res_valid_n = new_numpart;
            }
        }
    }
    if(need_l1) {
        const size_t old_l1_sz = std::min(g_wss.l1_pos_mark.size(), g_wss.l1_pos_of_slot.size());
        try {
            g_wss.l1_pos_mark.resize((size_t)new_numpart, 0u);
            g_wss.l1_pos_of_slot.resize((size_t)new_numpart, -1);
        } catch(...) {
            if(g_wss.l1_pos_mark.size() > old_l1_sz) {g_wss.l1_pos_mark.resize(old_l1_sz);}
            if(g_wss.l1_pos_of_slot.size() > old_l1_sz) {g_wss.l1_pos_of_slot.resize(old_l1_sz);}
            g_wss.l1_local_mut_abort = true;
        }
    }
}

void ml_whole_state_note_rearrange_begin(int orig_numpart, int new_numpart, bool has_conversions)
{
    if(!g_wss.macro_active && !g_wss.l1_active) {return;}
    if(kWsExecIsDevice) {
        Kokkos::DefaultExecutionSpace().fence("ws_rearrange_begin");
    }
    g_wss.in_rearrange              = true;
    g_wss.rearrange_has_conversions = has_conversions;
    g_wss.rearrange_touched_l0      = g_wss.macro_abort_pending || g_wss.macro_local_mut_abort;
    g_wss.rearrange_touched_l1      = g_wss.l1_abort_pending || g_wss.l1_local_mut_abort;
    g_wss.macro_local_mut_abort     = false;
    g_wss.l1_local_mut_abort        = false;

    const int max_n = std::max(orig_numpart, new_numpart);
    if(g_wss.macro_active && max_n > 0) {
        const bool want_sh = g_wss.promoted_mask.is_shared();
        if(!g_wss.promoted_mask.resize_preserve((size_t)max_n, (uint8_t)WS_OWN_NONE, want_sh)) {
            g_wss.rearrange_touched_l0 = true;
        }
        if(g_wss.y_res_valid_n > 0) {
            const WsResidual r_zero{};
            if(!g_wss.y_res_host.resize_preserve((size_t)max_n, r_zero, g_wss.y_res_host.is_shared())) {
                g_wss.rearrange_touched_l0 = true;
            } else {
                g_wss.y_res_valid_n = max_n;
            }
        }
    }
    if(g_wss.l1_active && max_n > 0) {
        const size_t old_l1_sz = std::min(g_wss.l1_pos_mark.size(), g_wss.l1_pos_of_slot.size());
        if((int)old_l1_sz < max_n) {
            try {
                g_wss.l1_pos_mark.resize((size_t)max_n, 0u);
                g_wss.l1_pos_of_slot.resize((size_t)max_n, -1);
            } catch(...) {
                if(g_wss.l1_pos_mark.size() > old_l1_sz) {g_wss.l1_pos_mark.resize(old_l1_sz);}
                if(g_wss.l1_pos_of_slot.size() > old_l1_sz) {g_wss.l1_pos_of_slot.resize(old_l1_sz);}
                g_wss.rearrange_touched_l1 = true;
            }
        }
    }
}

void ml_whole_state_note_rearrange_swap(int a, int b)
{
    if(!g_wss.in_rearrange || a == b || a < 0 || b < 0) {return;}
    if(g_wss.macro_active && !g_wss.rearrange_touched_l0) {
        if((size_t)a < g_wss.promoted_mask.size() && (size_t)b < g_wss.promoted_mask.size()) {
            const uint8_t ma = g_wss.promoted_mask[(size_t)a];
            const uint8_t mb = g_wss.promoted_mask[(size_t)b];
            if(g_wss.rearrange_has_conversions && (ma == WS_OWN_ACTIVE || mb == WS_OWN_ACTIVE)) {
                g_wss.rearrange_touched_l0 = true;
            } else {
                g_wss.promoted_mask[(size_t)a] = mb;
                g_wss.promoted_mask[(size_t)b] = ma;
                if(g_wss.y_res_valid_n > 0 &&
                   (size_t)a < g_wss.y_res_host.size() && (size_t)b < g_wss.y_res_host.size()) {
                    const WsResidual tmp = g_wss.y_res_host[(size_t)a];
                    g_wss.y_res_host[(size_t)a] = g_wss.y_res_host[(size_t)b];
                    g_wss.y_res_host[(size_t)b] = tmp;
                }
            }
        } else {
            g_wss.rearrange_touched_l0 = true;
        }
    }
    if(g_wss.l1_active && !g_wss.rearrange_touched_l1) {
        if((size_t)a < g_wss.l1_pos_mark.size() && (size_t)b < g_wss.l1_pos_mark.size()) {
            const int pa = ws_l1_pos_get(a);
            const int pb = ws_l1_pos_get(b);
            const bool a_act = (pa >= 0 && (size_t)pa < g_wss.l1_own_state.size() &&
                                g_wss.l1_own_state[(size_t)pa] == WS_OWN_ACTIVE);
            const bool b_act = (pb >= 0 && (size_t)pb < g_wss.l1_own_state.size() &&
                                g_wss.l1_own_state[(size_t)pb] == WS_OWN_ACTIVE);
            if(g_wss.rearrange_has_conversions && (a_act || b_act)) {
                g_wss.rearrange_touched_l1 = true;
            } else {
                ws_l1_pos_set(a, pb);
                ws_l1_pos_set(b, pa);
                if(pb >= 0 && (size_t)pb < g_wss.l1_active_idx.size()) {g_wss.l1_active_idx[(size_t)pb] = a;}
                if(pa >= 0 && (size_t)pa < g_wss.l1_active_idx.size()) {g_wss.l1_active_idx[(size_t)pa] = b;}
            }
        } else {
            g_wss.rearrange_touched_l1 = true;
        }
    }
}

void ml_whole_state_note_rearrange_elim_slot(int idx)
{
    if(!g_wss.in_rearrange || idx < 0) {return;}
    if(g_wss.macro_active) {
        if((size_t)idx < g_wss.promoted_mask.size()) {
            if(g_wss.promoted_mask[(size_t)idx] == WS_OWN_ACTIVE) {
                g_wss.rearrange_touched_l0 = true;
            }
            g_wss.promoted_mask[(size_t)idx] = WS_OWN_NONE;
        } else {
            g_wss.rearrange_touched_l0 = true;
        }
    }
    if(g_wss.l1_active) {
        if((size_t)idx < g_wss.l1_pos_mark.size()) {
            const int p = ws_l1_pos_get(idx);
            if(p >= 0 && (size_t)p < g_wss.l1_own_state.size()) {
                if(g_wss.l1_own_state[(size_t)p] == WS_OWN_ACTIVE) {
                    g_wss.rearrange_touched_l1 = true;
                }
                g_wss.l1_own_state[(size_t)p] = WS_OWN_NONE;
                g_wss.l1_active_idx[(size_t)p] = -1;
            }
            ws_l1_pos_set(idx, -1);
        } else {
            g_wss.rearrange_touched_l1 = true;
        }
    }
}

void ml_whole_state_note_rearrange_move(int dst, int src)
{
    if(!g_wss.in_rearrange || dst == src || dst < 0 || src < 0) {return;}
    if(g_wss.macro_active && !g_wss.rearrange_touched_l0) {
        if((size_t)dst < g_wss.promoted_mask.size() && (size_t)src < g_wss.promoted_mask.size()) {
            if(g_wss.promoted_mask[(size_t)dst] == WS_OWN_ACTIVE) {
                g_wss.rearrange_touched_l0 = true;
            } else {
                g_wss.promoted_mask[(size_t)dst] = g_wss.promoted_mask[(size_t)src];
                g_wss.promoted_mask[(size_t)src] = WS_OWN_NONE;
                if(g_wss.y_res_valid_n > 0 &&
                   (size_t)dst < g_wss.y_res_host.size() && (size_t)src < g_wss.y_res_host.size()) {
                    g_wss.y_res_host[(size_t)dst] = g_wss.y_res_host[(size_t)src];
                }
            }
        } else {
            g_wss.rearrange_touched_l0 = true;
        }
    }
    if(g_wss.l1_active && !g_wss.rearrange_touched_l1) {
        if((size_t)dst < g_wss.l1_pos_mark.size() && (size_t)src < g_wss.l1_pos_mark.size()) {
            const int pd = ws_l1_pos_get(dst);
            if(pd >= 0 && (size_t)pd < g_wss.l1_own_state.size()) {
                if(g_wss.l1_own_state[(size_t)pd] == WS_OWN_ACTIVE) {
                    g_wss.rearrange_touched_l1 = true;
                } else {
                    g_wss.l1_own_state[(size_t)pd] = WS_OWN_NONE;
                    g_wss.l1_active_idx[(size_t)pd] = -1;
                }
            }
            if(!g_wss.rearrange_touched_l1) {
                const int ps = ws_l1_pos_get(src);
                ws_l1_pos_set(dst, ps);
                ws_l1_pos_set(src, -1);
                if(ps >= 0 && (size_t)ps < g_wss.l1_active_idx.size()) {
                    g_wss.l1_active_idx[(size_t)ps] = dst;
                }
            }
        } else {
            g_wss.rearrange_touched_l1 = true;
        }
    }
}

void ml_whole_state_note_rearrange_end(int final_numpart, bool overflow_or_err)
{
    if(!g_wss.in_rearrange) {return;}
    g_wss.in_rearrange = false;

    int loc_abort[2] = {
        (g_wss.macro_active && (overflow_or_err || g_wss.rearrange_touched_l0)) ? 1 : 0,
        (g_wss.l1_active    && (overflow_or_err || g_wss.rearrange_touched_l1)) ? 1 : 0
    };
    int glob_abort[2]{};
    MPI_Allreduce(loc_abort, glob_abort, 2, MPI_INT, MPI_LOR, MPI_COMM_WORLD);

    long long dc = 0, rr = 0;
    ghost_exchange_topology_stamp(&dc, &rr);

    if(g_wss.macro_active) {
        if(glob_abort[0] != 0) {
            g_wss.macro_abort_pending = true;
        } else {
            const bool want_sh = g_wss.promoted_mask.is_shared();
            if(!g_wss.promoted_mask.resize_preserve((size_t)std::max(0, final_numpart), (uint8_t)WS_OWN_NONE, want_sh)) {
                g_wss.macro_abort_pending = true;
            } else {
                if(g_wss.y_res_valid_n > 0) {
                    const WsResidual r_zero{};
                    if(!g_wss.y_res_host.resize_preserve((size_t)std::max(0, final_numpart), r_zero, g_wss.y_res_host.is_shared())) {
                        g_wss.macro_abort_pending = true;
                    } else {
                        g_wss.y_res_valid_n = final_numpart;
                    }
                }
                if(!g_wss.macro_abort_pending) {
                    g_wss.topo_decomps_t0 = dc;
                    g_wss.rearrange_clean_survivals++;
                }
            }
        }
    }
    if(g_wss.l1_active) {
        if(glob_abort[1] != 0) {
            g_wss.l1_abort_pending = true;
        } else {
            g_wss.l1_topo_decomps_t0 = dc;
        }
    }
}

bool ml_whole_state_is_macro_active(void)   {return g_wss.macro_active;}
bool ml_whole_state_is_l1_active(void)      {return g_wss.l1_active;}
bool ml_whole_state_has_modeb_staged(void)  {return g_wss.modeb.staged;}
void ml_whole_state_on_controlled_stop(void)
{
    g_wss.l1_symp_close_pending = false;
    g_wss.l1_symp_idx.clear();
    g_wss.l1_symp_keys.clear();
    g_wss.l1_symp_a_roll.clear();
    g_wss.l1_symp_dtk_ex.clear();
    g_wss.l1_symp_dti_sub.clear();
    if(g_wss.modeb.staged) {
        g_wss.modeb.clear();
        ws_l1_release_context_only();
    }
}
bool ml_whole_state_has_pending_symp_close(void) {return g_wss.l1_symp_close_pending;}
void ml_whole_state_before_closing_kick(void)
{
    if(!g_wss.l1_symp_close_pending) {return;}
    const double t_symp0 = MPI_Wtime();
    g_wss.l1_symp_close_pending = false;
    const integertime symp_t0 = g_wss.l1_symp_t0;
    const integertime symp_t1 = g_wss.l1_symp_t1;
    auto eval_dv = [symp_t0, symp_t1](int i, const double ar[3], double dtk_ex, integertime dti_s, double dv_out[3]) -> bool {
        if(i < 0 || i >= NumPart) {return false;}
        const integertime t1_w = (symp_t1 > symp_t0) ? symp_t1 : All.Ti_Current;
        const integertime t0_w = (symp_t1 > symp_t0) ? symp_t0 : (t1_w - P[i].dt_step);
        return ws_eval_symp_close_dv(P[i], ar, dtk_ex, dti_s, t0_w, t1_w, dv_out);
    };
    auto apply_one = [&](int i, const double ar[3], double dtk_ex, integertime dti_s) -> bool {
        double dv[3];
        if(!eval_dv(i, ar, dtk_ex, dti_s, dv)) {return false;}
        for(int d = 0; d < 3; ++d) {
            P[i].Vel[d] += (MyFloat)dv[d];
            P[i].dp[d]  += (double)P[i].Mass * dv[d];
        }
        host_walk_shadow_update_particle(i);
        return true;
    };
    const bool topo_ok = ws_check_topo_collective(g_wss.l1_symp_ident_epoch,
                                                  g_wss.l1_symp_gas_elig_epoch, true);
    if(topo_ok) {
        int fast_ok_loc = 1;
        const size_t ns = g_wss.l1_symp_idx.size();
        if(ns > 0) {
            gizmo_gpu_sync_all();
            /* Validate all staged entries before mutating any particle so failure is atomic. */
            for(size_t k = 0; k < ns; ++k) {
                const double ar[3] = {g_wss.l1_symp_a_roll[k][0], g_wss.l1_symp_a_roll[k][1], g_wss.l1_symp_a_roll[k][2]};
                double dv_chk[3];
                if(!eval_dv(g_wss.l1_symp_idx[k], ar, g_wss.l1_symp_dtk_ex[k], g_wss.l1_symp_dti_sub[k], dv_chk)) {
                    fast_ok_loc = 0;
                    break;
                }
            }
        }
        int fast_ok_all = 0;
        MPI_Allreduce(&fast_ok_loc, &fast_ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!fast_ok_all) {
            gizmo_request_controlled_stop(90001106,
                "ml_whole_state_before_closing_kick: local pre-kick validation failed on committed L1 cohort",
                __FILE__, __LINE__, __FUNCTION__);
        } else if(ns > 0) {
            for(size_t k = 0; k < ns; ++k) {
                const double ar[3] = {g_wss.l1_symp_a_roll[k][0], g_wss.l1_symp_a_roll[k][1], g_wss.l1_symp_a_roll[k][2]};
                (void)apply_one(g_wss.l1_symp_idx[k], ar, g_wss.l1_symp_dtk_ex[k], g_wss.l1_symp_dti_sub[k]);
            }
            gpu_particles_arena_invalidate();
        }
    } else {
        /* Domain decomposition (cadence endpoint rebalance or mandatory extent/load rebuild) occurred
         * between endpoint commit and closing kick at t1: pre-screen ActiveParticleList with a compact
         * global Bloom filter (capped at 128 KB / 1,048,576 bits via Allreduce-OR, scaling near
         * O(n_glob_e) for typical cohorts and degrading cleanly to ActiveParticleList if saturated).
         * Keys combine (ID, child, gen, type) with bit-exact post-commit Vel (invariant across
         * domain exchange and pre-kick stellar mass loss; ws_mutually_exclusive_clear() guarantees
         * deep_orbit and ml_superstep cannot concurrently mutate velocities while L1 is active)
         * to disambiguate ID collisions under exact coverage. */
        long long n_loc_e = (long long)g_wss.l1_symp_keys.size(), n_glob_e = 0;
        MPI_Allreduce(&n_loc_e, &n_glob_e, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        if(n_glob_e > 0) {
            struct WsSympEntry {
                WsSympKey   key;
                double      a_roll[3];
                double      dtk_ex;
                integertime dti_sub;
            };
            struct WsSympQuery {
                WsSympKey key;
                int32_t   local_idx;
                int32_t   src_rank;
            };
            struct WsSympReply {
                int32_t     local_idx;
                int32_t     pad;
                double      a_roll[3];
                double      dtk_ex;
                integertime dti_sub;
            };
            auto key_hash64 = [](const WsSympKey &k) -> uint64_t {
                uint64_t h = k.ident.id ^ (k.ident.child * 0x9E3779B97F4A7C15ULL)
                           ^ (k.ident.gen * 0xBF58476D1CE4E5B9ULL)
                           ^ ((uint64_t)(uint32_t)k.ident.type * 0x94D049BB133111EBULL)
                           ^ (k.vbits[0] * 0xD6E8FEB86659FD93ULL)
                           ^ (k.vbits[1] * 0xA5A3564E27F8862DULL)
                           ^ (k.vbits[2] * 0x5851F42D4C957F2DULL);
                h ^= (h >> 30); h *= 0xBF58476D1CE4E5B9ULL;
                h ^= (h >> 27); h *= 0x94D049BB133111EBULL;
                h ^= (h >> 31);
                return h;
            };
            auto hash_owner = [&](const WsSympKey &k) -> int {
                return (int)(key_hash64(k) % (uint64_t)std::max(1, NTask));
            };
            size_t bloom_bits = 4096u;
            const size_t bloom_target = (size_t)std::min<long long>(1048576LL, std::max<long long>(4096LL, n_glob_e * 16LL));
            while(bloom_bits < bloom_target) {bloom_bits <<= 1;}
            const uint64_t bloom_mask = (uint64_t)(bloom_bits - 1u);
            const size_t   bloom_words = bloom_bits >> 6;
            std::vector<uint64_t> bloom;
            std::vector<int> sc, rc, sd, rd;
            std::vector<WsSympEntry> send_e, recv_e;
            std::vector<WsSympQuery> send_q, recv_q;
            std::vector<WsSympReply> send_r, recv_r;
            int alloc_loc = 1;
            try {
                bloom.assign(bloom_words, 0ULL);
                sc.assign(NTask, 0); rc.assign(NTask, 0); sd.assign(NTask, 0); rd.assign(NTask, 0);
                const size_t ns = g_wss.l1_symp_keys.size();
                for(size_t k = 0; k < ns; ++k) {
                    const uint64_t h = key_hash64(g_wss.l1_symp_keys[k]);
                    const uint64_t b1 = h & bloom_mask;
                    const uint64_t b2 = (h >> 24) & bloom_mask;
                    bloom[(size_t)(b1 >> 6)] |= (1ULL << (b1 & 63u));
                    bloom[(size_t)(b2 >> 6)] |= (1ULL << (b2 & 63u));
                    sc[(int)(h % (uint64_t)std::max(1, NTask))]++;
                }
                int tot_se = 0;
                for(int r = 0; r < NTask; ++r) {sd[r] = tot_se; tot_se += sc[r];}
                send_e.resize((size_t)tot_se);
                std::vector<int> cur = sd;
                for(size_t k = 0; k < ns; ++k) {
                    const int dst = hash_owner(g_wss.l1_symp_keys[k]);
                    WsSympEntry &e = send_e[(size_t)cur[dst]++];
                    e.key = g_wss.l1_symp_keys[k];
                    e.a_roll[0] = g_wss.l1_symp_a_roll[k][0];
                    e.a_roll[1] = g_wss.l1_symp_a_roll[k][1];
                    e.a_roll[2] = g_wss.l1_symp_a_roll[k][2];
                    e.dtk_ex    = g_wss.l1_symp_dtk_ex[k];
                    e.dti_sub   = g_wss.l1_symp_dti_sub[k];
                }
            } catch(...) {
                alloc_loc = 0;
            }
            int alloc_all = 0;
            MPI_Allreduce(&alloc_loc, &alloc_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            bool remap_ok = false;
            if(alloc_all) {
                MPI_Allreduce(MPI_IN_PLACE, bloom.data(), (int)bloom_words,
                              MPI_UNSIGNED_LONG_LONG, MPI_BOR, MPI_COMM_WORLD);
                auto bloom_may_contain = [&](const WsSympKey &k) -> bool {
                    const uint64_t h = key_hash64(k);
                    const uint64_t b1 = h & bloom_mask;
                    const uint64_t b2 = (h >> 24) & bloom_mask;
                    return ((bloom[(size_t)(b1 >> 6)] & (1ULL << (b1 & 63u))) != 0ULL) &&
                           ((bloom[(size_t)(b2 >> 6)] & (1ULL << (b2 & 63u))) != 0ULL);
                };
                MPI_Datatype dt_e = MPI_DATATYPE_NULL, dt_q = MPI_DATATYPE_NULL, dt_r = MPI_DATATYPE_NULL;
                MPI_Type_contiguous((int)sizeof(WsSympEntry), MPI_BYTE, &dt_e); MPI_Type_commit(&dt_e);
                MPI_Type_contiguous((int)sizeof(WsSympQuery), MPI_BYTE, &dt_q); MPI_Type_commit(&dt_q);
                MPI_Type_contiguous((int)sizeof(WsSympReply), MPI_BYTE, &dt_r); MPI_Type_commit(&dt_r);

                MPI_Alltoall(sc.data(), 1, MPI_INT, rc.data(), 1, MPI_INT, MPI_COMM_WORLD);
                int tot_re = 0;
                for(int r = 0; r < NTask; ++r) {rd[r] = tot_re; tot_re += rc[r];}
                int ok1_loc = 1;
                try {recv_e.resize((size_t)tot_re);} catch(...) {ok1_loc = 0;}
                int ok1_all = 0;
                MPI_Allreduce(&ok1_loc, &ok1_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                if(ok1_all) {
                    MPI_Alltoallv(send_e.empty() ? nullptr : send_e.data(), sc.data(), sd.data(), dt_e,
                                  recv_e.empty() ? nullptr : recv_e.data(), rc.data(), rd.data(), dt_e, MPI_COMM_WORLD);
                    std::sort(recv_e.begin(), recv_e.end(), [](const WsSympEntry &a, const WsSympEntry &b) {
                        return ws_symp_key_less(a.key, b.key);
                    });
                    /* Enforce exact uniqueness of (ID, child, gen, type, Vel) keys collectively. */
                    std::vector<WsSympEntry> uniq_e;
                    int ok2_loc = 1;
                    try {
                        uniq_e.reserve(recv_e.size());
                        for(size_t k = 0; k < recv_e.size(); ) {
                            size_t j = k + 1;
                            while(j < recv_e.size() && ws_symp_key_eq(recv_e[k].key, recv_e[j].key)) {++j;}
                            if(j > k + 1) {ok2_loc = 0; break;}
                            uniq_e.push_back(recv_e[k]);
                            k = j;
                        }
                        if(ok2_loc) {
                            std::fill(sc.begin(), sc.end(), 0);
                            const int n_act = (int)ActiveParticleList.size();
                            for(int a = 0; a < n_act; ++a) {
                                const int i = ActiveParticleList[(size_t)a];
                                if(i < 0 || i >= NumPart || !ws_symp_close_eligible(P[i])) {continue;}
                                const WsSympKey pk = ws_make_symp_key(P[i]);
                                if(!bloom_may_contain(pk)) {continue;}
                                sc[hash_owner(pk)]++;
                            }
                            int tot_sq = 0;
                            for(int r = 0; r < NTask; ++r) {sd[r] = tot_sq; tot_sq += sc[r];}
                            send_q.resize((size_t)tot_sq);
                            std::vector<int> cur = sd;
                            for(int a = 0; a < n_act; ++a) {
                                const int i = ActiveParticleList[(size_t)a];
                                if(i < 0 || i >= NumPart || !ws_symp_close_eligible(P[i])) {continue;}
                                const WsSympKey pk = ws_make_symp_key(P[i]);
                                if(!bloom_may_contain(pk)) {continue;}
                                const int dst = hash_owner(pk);
                                send_q[(size_t)cur[dst]++] = WsSympQuery{pk, (int32_t)i, (int32_t)ThisTask};
                            }
                        }
                    } catch(...) {
                        ok2_loc = 0;
                    }
                    int ok2_all = 0;
                    MPI_Allreduce(&ok2_loc, &ok2_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                    if(ok2_all) {
                        MPI_Alltoall(sc.data(), 1, MPI_INT, rc.data(), 1, MPI_INT, MPI_COMM_WORLD);
                        int tot_rq = 0;
                        for(int r = 0; r < NTask; ++r) {rd[r] = tot_rq; tot_rq += rc[r];}
                        int ok3_loc = 1;
                        try {recv_q.resize((size_t)tot_rq);} catch(...) {ok3_loc = 0;}
                        int ok3_all = 0;
                        MPI_Allreduce(&ok3_loc, &ok3_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                        if(ok3_all) {
                            MPI_Alltoallv(send_q.empty() ? nullptr : send_q.data(), sc.data(), sd.data(), dt_q,
                                          recv_q.empty() ? nullptr : recv_q.data(), rc.data(), rd.data(), dt_q, MPI_COMM_WORLD);
                            std::fill(sc.begin(), sc.end(), 0);
                            std::vector<uint8_t> entry_cnt;
                            std::vector<size_t>  entry_first_q;
                            int ok4_loc = 1;
                            try {
                                entry_cnt.assign(uniq_e.size(), 0u);
                                entry_first_q.assign(uniq_e.size(), 0u);
                                for(size_t qi = 0; qi < recv_q.size(); ++qi) {
                                    WsSympEntry qk{}; qk.key = recv_q[qi].key;
                                    auto it = std::lower_bound(uniq_e.begin(), uniq_e.end(), qk,
                                        [](const WsSympEntry &a, const WsSympEntry &b) {return ws_symp_key_less(a.key, b.key);});
                                    if(it != uniq_e.end() && ws_symp_key_eq(it->key, qk.key)) {
                                        const size_t ei = (size_t)(it - uniq_e.begin());
                                        if(entry_cnt[ei] != 0u) {ok4_loc = 0; break;}
                                        entry_cnt[ei]     = 1u;
                                        entry_first_q[ei] = qi;
                                    }
                                }
                                if(ok4_loc) {
                                    for(size_t ei = 0; ei < uniq_e.size(); ++ei) {
                                        if(entry_cnt[ei] != 1u) {ok4_loc = 0; break;}
                                        const int dst = recv_q[entry_first_q[ei]].src_rank;
                                        if(dst >= 0 && dst < NTask) {
                                            sc[dst]++;
                                        } else {
                                            ok4_loc = 0;
                                            break;
                                        }
                                    }
                                }
                                if(ok4_loc) {
                                    int tot_sr = 0;
                                    for(int r = 0; r < NTask; ++r) {sd[r] = tot_sr; tot_sr += sc[r];}
                                    send_r.resize((size_t)tot_sr);
                                    std::vector<int> cur = sd;
                                    for(size_t ei = 0; ei < uniq_e.size(); ++ei) {
                                        const WsSympQuery &qq = recv_q[entry_first_q[ei]];
                                        const WsSympEntry &ee = uniq_e[ei];
                                        WsSympReply &rep = send_r[(size_t)cur[qq.src_rank]++];
                                        rep.local_idx = qq.local_idx;
                                        rep.pad       = 0;
                                        rep.a_roll[0] = ee.a_roll[0];
                                        rep.a_roll[1] = ee.a_roll[1];
                                        rep.a_roll[2] = ee.a_roll[2];
                                        rep.dtk_ex    = ee.dtk_ex;
                                        rep.dti_sub   = ee.dti_sub;
                                    }
                                }
                            } catch(...) {
                                ok4_loc = 0;
                            }
                            int ok4_all = 0;
                            MPI_Allreduce(&ok4_loc, &ok4_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                            if(ok4_all) {
                                MPI_Alltoall(sc.data(), 1, MPI_INT, rc.data(), 1, MPI_INT, MPI_COMM_WORLD);
                                int tot_rr = 0;
                                for(int r = 0; r < NTask; ++r) {rd[r] = tot_rr; tot_rr += rc[r];}
                                int ok5_loc = 1;
                                try {recv_r.resize((size_t)tot_rr);} catch(...) {ok5_loc = 0;}
                                int ok5_all = 0;
                                MPI_Allreduce(&ok5_loc, &ok5_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                                if(ok5_all) {
                                    MPI_Alltoallv(send_r.empty() ? nullptr : send_r.data(), sc.data(), sd.data(), dt_r,
                                                  recv_r.empty() ? nullptr : recv_r.data(), rc.data(), rd.data(), dt_r, MPI_COMM_WORLD);
                                    /* Validate every remapped entry across all ranks before mutating any particle (atomic). */
                                    int val_loc = 1;
                                    if(!recv_r.empty()) {
                                        gizmo_gpu_sync_all();
                                        for(const auto &rep : recv_r) {
                                            double dv_chk[3];
                                            if(!eval_dv((int)rep.local_idx, rep.a_roll, rep.dtk_ex, rep.dti_sub, dv_chk)) {
                                                val_loc = 0;
                                                break;
                                            }
                                        }
                                    }
                                    int val_all = 0;
                                    MPI_Allreduce(&val_loc, &val_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                                    if(val_all) {
                                        long long applied_loc = 0;
                                        for(const auto &rep : recv_r) {
                                            if(apply_one((int)rep.local_idx, rep.a_roll, rep.dtk_ex, rep.dti_sub)) {applied_loc++;}
                                        }
                                        if(applied_loc > 0) {gpu_particles_arena_invalidate();}
                                        long long applied_glob = 0;
                                        MPI_Allreduce(&applied_loc, &applied_glob, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
                                        remap_ok = (applied_glob == n_glob_e);
                                    }
                                }
                            }
                        }
                    }
                }
                MPI_Type_free(&dt_e);
                MPI_Type_free(&dt_q);
                MPI_Type_free(&dt_r);
            }
            if(!remap_ok) {
                gizmo_request_controlled_stop(90001105,
                    "ml_whole_state_before_closing_kick: collective remap/coverage failure after domain decomp",
                    __FILE__, __LINE__, __FUNCTION__);
            }
        }
    }
    g_wss.l1_symp_idx.clear();
    g_wss.l1_symp_keys.clear();
    g_wss.l1_symp_a_roll.clear();
    g_wss.l1_symp_dtk_ex.clear();
    g_wss.l1_symp_dti_sub.clear();
    g_wss.wall_item1_s += (MPI_Wtime() - t_symp0);
}
bool ml_whole_state_window_open(void)       {return g_wss.macro_active || g_wss.l1_active;}
void ml_whole_state_before_restart_write(void)
{
    if(g_wss.macro_active || (g_wss.l1_active && !g_wss.l1_is_standalone)) {
        const uint64_t ser = g_wss.macro_active ? g_wss.l0_ckpt_serial : g_wss.l1_ckpt_serial;
        if(!ws_restore_rollback_ckpt(ser)) {
            gizmo_request_controlled_stop(90001099, "ml_whole_state_step: rollback ckpt restore failed", __FILE__, __LINE__, __FUNCTION__);
        }
    }
}
bool ml_whole_state_is_assigning_t0(void)
{
    return (g_wss.l1_active && (All.Ti_Current == g_wss.l1_t0)) ||
           (g_wss.macro_active && (All.Ti_Current == g_wss.macro_t0));
}
bool ml_whole_state_is_macro_endpoint(void) {return g_wss.macro_active && (All.Ti_Current >= g_wss.macro_t1);}
bool ml_whole_state_is_l1_endpoint(void)    {return g_wss.l1_active && (All.Ti_Current >= g_wss.l1_t1);}
bool ml_whole_state_needs_tree_rebuild(void) {return g_wss.last_item1_needs_tree_rebuild;}
bool ml_whole_state_has_abort_pending(void)
{
    ws_sync_local_mut_aborts_collective();
    return g_wss.macro_abort_pending || g_wss.l1_abort_pending;
}
bool ml_whole_state_requires_native_all_ops(void)
{
    return (g_ml_whole_state_mode_param == 2) && ws_any_capture_or_audit_active();
}
bool ml_whole_state_all_promoted(void)
{
    if(g_wss.l1_active && (All.Ti_Current == g_wss.l1_t0)) {return g_wss.l1_all_promoted;}
    return g_wss.macro_active && g_wss.macro_all_promoted;
}
bool ml_whole_state_particle_is_promoted(int i)
{
    if(g_wss.l1_active && (All.Ti_Current == g_wss.l1_t0)) {
        return (i >= 0 && (size_t)i < g_wss.l1_assign_mark.size() &&
                g_wss.l1_assign_mark[(size_t)i] == g_wss.l1_assign_stamp);
    }
    return (g_wss.macro_active && i >= 0 && (size_t)i < g_wss.promoted_mask.size() &&
            g_wss.promoted_mask[(size_t)i] == WS_OWN_ACTIVE);
}
bool ml_whole_state_skip_hermite_particle(int i)
{
#ifdef HERMITE_INTEGRATION
    if((g_wss.l0_hermite_epoch == 0ULL && g_wss.l1_hermite_epoch == 0ULL) || i < 0 || i >= NumPart || P[i].Mass <= 0.0) {return false;}
    /* Exact R8 migration-carried Hermite guard written at Item-1 and cleared on init/restart/sink/merge_split:
     * requires active epoch, matching (TimeBin, Ti_begstep) of that window, and exact 4-tuple identity match. */
    const uint64_t ep = P[i].ml_ws_hermite_guard.guard_epoch;
    if(ep == 0ULL) {return false;}
    const bool match_l0 = (ep == g_wss.l0_hermite_epoch) && g_wss.macro_active &&
                          (P[i].TimeBin == g_wss.macro_bin) && (P[i].Ti_begstep == g_wss.macro_t0);
    const bool match_l1 = (ep == g_wss.l1_hermite_epoch) && g_wss.l1_active &&
                          (P[i].TimeBin == g_wss.l1_bin) && (P[i].Ti_begstep == g_wss.l1_t0);
    if((match_l0 || match_l1) &&
       P[i].ml_ws_hermite_guard.guard_id        == P[i].ID &&
       P[i].ml_ws_hermite_guard.guard_child_num == P[i].ID_child_number &&
       P[i].ml_ws_hermite_guard.guard_gen       == P[i].ID_generation &&
       P[i].ml_ws_hermite_guard.guard_type      == (int32_t)P[i].Type) {
        return true;
    }
#else
    (void)i;
#endif
    return false;
}
bool ml_whole_state_skip_hermite_pass(void)
{
#ifdef HERMITE_INTEGRATION
    if(g_wss.l0_hermite_epoch == 0ULL && g_wss.l1_hermite_epoch == 0ULL) {return false;}
    int all_skip_loc = 1;
    for(size_t a = 0; a < ActiveParticleList.size(); ++a) {
        const int i = ActiveParticleList[a];
        if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
        if(!ml_whole_state_skip_hermite_particle(i)) {all_skip_loc = 0; break;}
    }
    int all_skip_glob = 0;
    MPI_Allreduce(&all_skip_loc, &all_skip_glob, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    return (all_skip_glob != 0);
#else
    return false;
#endif
}
int  ml_whole_state_active_bin(void)
{
    if(g_wss.l1_active && (All.Ti_Current == g_wss.l1_t0)) {return g_wss.l1_bin;}
    return g_wss.macro_bin;
}
integertime ml_whole_state_active_dt_step(void)
{
    if(g_wss.l1_active && (All.Ti_Current == g_wss.l1_t0)) {return g_wss.l1_dt_step;}
    return g_wss.macro_active ? g_wss.macro_dt_step : 0;
}

bool ml_whole_state_override_pm_step(integertime *out_ti_step_pm)
{
    if(!(g_wss.macro_active && All.Ti_Current == g_wss.macro_t0) || !g_wss.macro_override_pm || !out_ti_step_pm) {return false;}
    *out_ti_step_pm = g_wss.macro_dt_step;
    return true;
}

void ml_whole_state_after_hermite_opening_pass(void)
{
#ifdef HERMITE_INTEGRATION
    if(g_ml_whole_state_mode_param != 2 || !g_wss.modeb.staged ||
       !g_wss.modeb.eval_deferred_for_hermite || All.Ti_Current != g_wss.modeb.t0) {return;}
    const size_t n_l1 = g_wss.l1_active_idx.size();
    gizmo_gpu_sync_all();
    for(size_t a = 0; a < n_l1 && a < g_wss.modeb.cohort_t0_P.size(); ++a) {
        if(g_wss.l1_own_state[a] != WS_OWN_ACTIVE) {continue;}
        const int i = g_wss.l1_active_idx[a];
        const bool elig = (i >= 0 && i < NumPart && eligible_for_hermite(i, P));
        if(a < g_wss.modeb.cohort_hermite_elig.size()) {
            g_wss.modeb.cohort_hermite_elig[a] = elig ? 1u : 0u;
        }
        if(!elig) {continue;}
        particle_data &pt0 = g_wss.modeb.cohort_t0_P[a];
        const bool grav_changed = (P[i].GravAccel[0] != pt0.GravAccel[0] ||
                                   P[i].GravAccel[1] != pt0.GravAccel[1] ||
                                   P[i].GravAccel[2] != pt0.GravAccel[2]);
        pt0.GravAccel = P[i].GravAccel;
        pt0.GravJerk  = P[i].GravJerk;
#ifdef BOX_SHEARING
        /* GravAccel_ShearingSheet() adds explicit Coriolis (+2*omega*Vel[ph], -2*omega*Vel[0])
         * to particles re-evaluated during the HermiteOnlyFlag pass (analytic_gravity.h:312-316);
         * strip it when updating pre_coriolis_grav, and preserve the cached value for retained walks. */
        if(grav_changed && g_wss.pre_coriolis_ti == All.Ti_Current && !g_wss.pre_coriolis_grav.empty()) {
            const WsIdentKey key{(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number,
                                 (uint64_t)P[i].ID_generation, (int32_t)P[i].Type, 0};
            auto it = std::lower_bound(g_wss.pre_coriolis_grav.begin(), g_wss.pre_coriolis_grav.end(), key,
                                       [](const std::pair<WsIdentKey, Vec3<double>> &e, const WsIdentKey &k) {
                                           return ws_ident_less(e.first, k);
                                       });
            if(it != g_wss.pre_coriolis_grav.end() && ws_ident_eq(it->first, key)) {
                const int ph = BOX_SHEARING_PHI_COORDINATE;
                const double omega = BOX_SHEARING_OMEGA_BOX_CENTER;
                Vec3<double> ag_nocor{(double)P[i].GravAccel[0], (double)P[i].GravAccel[1], (double)P[i].GravAccel[2]};
                ag_nocor[0]  -= 2.0 * omega * (double)P[i].Vel[ph];
                ag_nocor[ph] += 2.0 * omega * (double)P[i].Vel[0];
                it->second = ag_nocor;
            }
        }
#else
        (void)grav_changed;
#endif
#if defined(EVALPOTENTIAL) || defined(COMPUTE_POTENTIAL_ENERGY) || defined(OUTPUT_POTENTIAL)
        pt0.Potential = P[i].Potential;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
        pt0.tidal_tensorps = P[i].tidal_tensorps;
#endif
    }
    const int s = g_wss.modeb.s_idx;
    int reg = g_wss.modeb.regime;
    const double t_roll0 = MPI_Wtime();
    bool no_backoff = false;
    if(!ws_l1_eval_residuals_pre_move(s, reg, g_wss.modeb.l1_bin,
                                      g_wss.modeb.dti_l1, g_wss.modeb.dti_dom,
                                      g_wss.modeb.cert_mask[0], g_wss.modeb.cert_mask[1],
                                      g_wss.modeb.pm_synced_at_t0, g_wss.modeb.ti_pm_nat_at_t0,
                                      &g_wss.modeb, &no_backoff)) {
        g_wss.modeb.clear();
        ws_l1_release_context_only();
        if(s >= 0 && s < WS_NL1) {
            g_wss.l1_rej_pre[s]++;
            if(!no_backoff) {ws_note_l1_slot_reject(s);}
        }
        return;
    }
    {
        const double dt_r_loc = MPI_Wtime() - t_roll0;
        double dt_r_max = 0.0;
        MPI_Allreduce(&dt_r_loc, &dt_r_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if(s >= 0 && s < WS_NL1) {
            g_wss.ema_l1_rollout_s[s] = (g_wss.ema_l1_rollout_s[s] > 0.0)
                ? (0.8 * g_wss.ema_l1_rollout_s[s] + 0.2 * dt_r_max) : dt_r_max;
        }
    }
    g_wss.modeb.regime = reg;
    g_wss.modeb.eval_deferred_for_hermite = false;
    if(g_wss.modeb.shadow_deferred_for_hermite) {
        ws_l1_capture_shadow_samples_and_ledger(s, reg, g_wss.modeb.t0, g_wss.modeb.dti_l1,
                                                g_wss.modeb.active_gen, &g_wss.modeb);
        g_wss.modeb.clear();
        ws_l1_release_context_only();
    }
#endif
}

void ml_whole_state_after_opening_kick(void)
{
    if(g_ml_whole_state_mode_param != 2) {return;}
    if((g_wss.modeb.staged && All.Ti_Current == g_wss.modeb.t0) ||
       (g_wss.l1_active && All.Ti_Current == g_wss.l1_t0)) {
        ws_l1_after_opening_kick();
        return;
    }
    if(!(g_wss.macro_active && All.Ti_Current == g_wss.macro_t0)) {return;}
    if(g_wss.y_res_valid_n != NumPart || (int)g_wss.y_res_host.size() < NumPart || (int)g_wss.promoted_mask.size() != NumPart) {return;}
    const double t_start = MPI_Wtime();
    const integertime t0_step = g_wss.macro_t0;
    const integertime t1_step = g_wss.macro_t1;
    struct DriftKickTableView tables_dev{};
    const bool use_gpu = ws_can_run_gpu_inplace(NumPart) &&
                         g_wss.promoted_mask.is_shared() &&
                         g_wss.y_res_host.is_shared() &&
                         (drift_kick_table_mirror_refresh(&g_wss.d_dk_tables, &tables_dev) == 0);
    if(use_gpu) {
        const particle_data *kp = P;
        const gas_cell_data *kc = CellP;
        const uint8_t       *pm = g_wss.promoted_mask.data();
        WsResidual          *yr = g_wss.y_res_host.data();
        const int ngas = N_gas;
#ifdef GR_DRIFT_REINVERTS
        struct EosTableView eos_tables = eos_tables_view();
#endif
        GIZMO_GPU_ENSURE_ALL_FRESH();
        Kokkos::parallel_for("ws_after_open_kick_gpu", Kokkos::RangePolicy<int>(0, NumPart),
            KOKKOS_LAMBDA(const int i) {
                if(pm[i] != WS_OWN_ACTIVE) {return;}
                WsResidual &r = yr[i];
                const bool is_gas = (kp[i].Type == 0 && kc != nullptr && i < ngas);
                particle_data p_tmp = kp[i];
                p_tmp.Ti_current = t0_step;
                double x1_arr[3] = {0.0, 0.0, 0.0};
#ifdef GR_DRIFT_REINVERTS
                gas_cell_data c_tmp{};
                if(is_gas) {c_tmp = kc[i];}
                drift_particle_impl(0, t1_step, &p_tmp, is_gas ? &c_tmp : nullptr, &tables_dev, &eos_tables, -1);
                for(int d = 0; d < 3; ++d) {x1_arr[d] = (double)p_tmp.Pos[d];}
#else
                gas_cell_data c_ro{};
                if(is_gas) {c_ro = kc[i];}
                particle_motion_prediction motion(&p_tmp, is_gas ? &c_ro : nullptr, 0);
                predict_particle_motion(motion, t1_step, &tables_dev);
                for(int d = 0; d < 3; ++d) {x1_arr[d] = (double)motion.pos()[d];}
#endif
                for(int d = 0; d < 3; ++d) {
                    const double x0 = (double)kp[i].Pos[d];
                    const double x1 = x1_arr[d];
                    r.x_und[d]    = x1;
                    r.x_abs[d]    = fabs(x0) + fabs(x1 - x0);
                    r.v_exp[d]    = (double)kp[i].Vel[d];
                    r.v_pm_abs[d] = 0.0;
                }
                if(is_gas) {
                    r.u_exp = (double)kc[i].InternalEnergy;
#ifdef MAGNETIC
                    for(int d = 0; d < 3; ++d) {r.B_exp[d] = (double)kc[i].B[d];}
#endif
                } else {
                    r.u_exp = 0.0;
#ifdef MAGNETIC
                    for(int d = 0; d < 3; ++d) {r.B_exp[d] = 0.0;}
#endif
                }
            });
        Kokkos::DefaultExecutionSpace().fence("ws_after_open_kick_done");
    } else {
        gizmo_gpu_sync_all();
        struct DriftKickTableView tables = drift_kick_table_view_host();
#ifdef GR_DRIFT_REINVERTS
        struct EosTableView eos_tables   = eos_tables_view();
#endif
        const uint8_t *pm = g_wss.promoted_mask.data();
        WsResidual    *yr = g_wss.y_res_host.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for(int i = 0; i < NumPart; ++i) {
            if(pm[i] != WS_OWN_ACTIVE) {continue;}
            WsResidual &r = yr[i];
            const bool is_gas = (P[i].Type == 0 && CellP != nullptr && i < N_gas);
            particle_data p_tmp = P[i];
            p_tmp.Ti_current = t0_step;
            double x1_arr[3]{};
#ifdef GR_DRIFT_REINVERTS
            gas_cell_data c_tmp{};
            if(is_gas) {c_tmp = CellP[i];}
            drift_particle_impl(0, t1_step, &p_tmp, is_gas ? &c_tmp : nullptr, &tables, &eos_tables, -1);
            for(int d = 0; d < 3; ++d) {x1_arr[d] = (double)p_tmp.Pos[d];}
#else
            particle_motion_prediction motion(&p_tmp, is_gas ? &CellP[i] : nullptr, 0);
            predict_particle_motion(motion, t1_step, &tables);
            for(int d = 0; d < 3; ++d) {x1_arr[d] = (double)motion.pos()[d];}
#endif
            for(int d = 0; d < 3; ++d) {
                const double x0 = (double)P[i].Pos[d];
                const double x1 = x1_arr[d];
                r.x_und[d]    = x1;
                r.x_abs[d]    = fabs(x0) + fabs(x1 - x0);
                r.v_exp[d]    = (double)P[i].Vel[d];
                r.v_pm_abs[d] = 0.0;
            }
            if(is_gas) {
                r.u_exp = (double)CellP[i].InternalEnergy;
#ifdef MAGNETIC
                for(int d = 0; d < 3; ++d) {r.B_exp[d] = (double)CellP[i].B[d];}
#endif
            } else {
                r.u_exp = 0.0;
#ifdef MAGNETIC
                for(int d = 0; d < 3; ++d) {r.B_exp[d] = 0.0;}
#endif
            }
        }
    }
    g_wss.exp_state_ready = true;
    g_wss.wall_pm_track_s += (MPI_Wtime() - t_start);
}

void ml_whole_state_on_interior_pm_kick(double dt_gravkick)
{
#ifdef PMGRID
    if(g_ml_whole_state_mode_param != 2) {return;}
    if(g_wss.l1_active) {
        ws_l1_on_interior_pm_kick(dt_gravkick);
    }
    if(!g_wss.macro_active || !g_wss.exp_state_ready) {return;}
    if(All.Ti_Current <= g_wss.macro_t0 || All.Ti_Current >= g_wss.macro_t1) {return;}
    const bool loc_sz_ok = (g_wss.y_res_valid_n == NumPart &&
                            (int)g_wss.y_res_host.size() >= NumPart &&
                            (int)g_wss.promoted_mask.size() == NumPart);
    if(!ws_check_topo_collective(g_wss.topo_decomps_t0, g_wss.topo_rearranges_t0, loc_sz_ok)) {
        g_wss.macro_abort_pending = true; /* rank-uniform via MPI_LAND */
        return;
    }
    const double t_start = MPI_Wtime();
    const integertime t_now   = All.Ti_Current;
    const integertime t1_step = g_wss.macro_t1;
    struct DriftKickTableView tables_dev{};
    const bool use_gpu = ws_can_run_gpu_inplace(NumPart) &&
                         g_wss.promoted_mask.is_shared() &&
                         g_wss.y_res_host.is_shared() &&
                         (drift_kick_table_mirror_refresh(&g_wss.d_dk_tables, &tables_dev) == 0);
    if(use_gpu) {
        const particle_data *kp = P;
        const gas_cell_data *kc = CellP;
        const uint8_t       *pm = g_wss.promoted_mask.data();
        WsResidual          *yr = g_wss.y_res_host.data();
        const int ngas = N_gas;
#ifdef GR_DRIFT_REINVERTS
        struct EosTableView eos_tables = eos_tables_view();
#endif
        GIZMO_GPU_ENSURE_ALL_FRESH();
        Kokkos::parallel_for("ws_interior_pm_kick_gpu", Kokkos::RangePolicy<int>(0, NumPart),
            KOKKOS_LAMBDA(const int i) {
                if(pm[i] != WS_OWN_ACTIVE || kp[i].Mass <= 0.0) {return;}
#ifdef CBE_INTEGRATOR_RAD_OWN_MESH
                if(CBE_INTEGRATOR_RAD_DOES_TYPE(kp[i].Type)) {return;}
#endif
                const bool is_gas = (kp[i].Type == 0 && kc != nullptr && i < ngas);
                const Vec3<double> dvel = kp[i].GravPM * dt_gravkick;
                particle_data p_after  = kp[i];
                particle_data p_before = p_after;
                p_before.Vel -= dvel;
#ifdef STELLAR_DILATION_LOCAL_FRAME
                if(kp[i].Type == 4) {p_before.vel_of_nearest_special -= dvel;}
#endif
                p_before.Ti_current = t_now;
                p_after.Ti_current  = t_now;
                double dx0 = 0.0, dx1 = 0.0, dx2 = 0.0;
#ifdef GR_DRIFT_REINVERTS
                gas_cell_data c_after{}, c_before{};
                if(is_gas) {
                    c_after = kc[i];
                    c_before = c_after;
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) && (HYDRO_FIX_MESH_MOTION >= 5)
                    c_before.ParticleVel -= dvel;
#endif
                }
                drift_particle_impl(0, t1_step, &p_before, is_gas ? &c_before : nullptr, &tables_dev, &eos_tables, -1);
                drift_particle_impl(0, t1_step, &p_after,  is_gas ? &c_after  : nullptr, &tables_dev, &eos_tables, -1);
                dx0 = (double)p_after.Pos[0] - (double)p_before.Pos[0];
                dx1 = (double)p_after.Pos[1] - (double)p_before.Pos[1];
                dx2 = (double)p_after.Pos[2] - (double)p_before.Pos[2];
#else
                gas_cell_data c_after_loc{}, c_before_loc{};
                if(is_gas) {
                    c_after_loc  = kc[i];
                    c_before_loc = c_after_loc;
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) && (HYDRO_FIX_MESH_MOTION >= 5)
                    c_before_loc.ParticleVel -= dvel;
#endif
                }
                particle_motion_prediction m_before(&p_before, is_gas ? &c_before_loc : nullptr, 0);
                particle_motion_prediction m_after(&p_after,   is_gas ? &c_after_loc  : nullptr, 0);
                predict_particle_motion(m_before, t1_step, &tables_dev);
                predict_particle_motion(m_after,  t1_step, &tables_dev);
                dx0 = (double)m_after.pos()[0] - (double)m_before.pos()[0];
                dx1 = (double)m_after.pos()[1] - (double)m_before.pos()[1];
                dx2 = (double)m_after.pos()[2] - (double)m_before.pos()[2];
#endif
                NEAREST_XYZ(dx0, dx1, dx2, -1);
                const double dx_pm[3] = {dx0, dx1, dx2};
                WsResidual &r = yr[i];
                for(int d = 0; d < 3; ++d) {
                    const double dv_pm = (double)dvel[d];
                    r.v_exp[d]    += dv_pm;
                    r.v_pm_abs[d] += fabs(dv_pm);
                    r.x_und[d]    += dx_pm[d];
                    r.x_abs[d]    += fabs(dx_pm[d]);
                }
            });
        Kokkos::DefaultExecutionSpace().fence("ws_interior_pm_kick_done");
    } else {
        gizmo_gpu_sync_all();
        struct DriftKickTableView tables = drift_kick_table_view_host();
#ifdef GR_DRIFT_REINVERTS
        struct EosTableView eos_tables   = eos_tables_view();
#endif
        const uint8_t *pm = g_wss.promoted_mask.data();
        WsResidual    *yr = g_wss.y_res_host.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for(int i = 0; i < NumPart; ++i) {
            if(pm[i] != WS_OWN_ACTIVE || P[i].Mass <= 0.0) {continue;}
#ifdef CBE_INTEGRATOR_RAD_OWN_MESH
            if(CBE_INTEGRATOR_RAD_DOES_TYPE(P[i].Type)) {continue;}
#endif
            const bool is_gas = (P[i].Type == 0 && CellP != nullptr && i < N_gas);
            const Vec3<double> dvel = P[i].GravPM * dt_gravkick;
            particle_data p_after  = P[i];
            particle_data p_before = p_after;
            p_before.Vel -= dvel;
#ifdef STELLAR_DILATION_LOCAL_FRAME
            if(P[i].Type == 4) {p_before.vel_of_nearest_special -= dvel;}
#endif
            p_before.Ti_current = t_now;
            p_after.Ti_current  = t_now;
            double dx0 = 0.0, dx1 = 0.0, dx2 = 0.0;
#ifdef GR_DRIFT_REINVERTS
            gas_cell_data c_after{}, c_before{};
            if(is_gas) {
                c_after = CellP[i];
                c_before = c_after;
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) && (HYDRO_FIX_MESH_MOTION >= 5)
                c_before.ParticleVel -= dvel;
#endif
            }
            drift_particle_impl(0, t1_step, &p_before, is_gas ? &c_before : nullptr, &tables, &eos_tables, -1);
            drift_particle_impl(0, t1_step, &p_after,  is_gas ? &c_after  : nullptr, &tables, &eos_tables, -1);
            dx0 = (double)p_after.Pos[0] - (double)p_before.Pos[0];
            dx1 = (double)p_after.Pos[1] - (double)p_before.Pos[1];
            dx2 = (double)p_after.Pos[2] - (double)p_before.Pos[2];
#else
            gas_cell_data *c_after_ptr  = is_gas ? &CellP[i] : nullptr;
            gas_cell_data *c_before_ptr = c_after_ptr;
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) && (HYDRO_FIX_MESH_MOTION >= 5)
            gas_cell_data c_before_mfv{};
            if(is_gas) {
                c_before_mfv = CellP[i];
                c_before_mfv.ParticleVel -= dvel;
                c_before_ptr = &c_before_mfv;
            }
#endif
            particle_motion_prediction m_before(&p_before, c_before_ptr, 0);
            particle_motion_prediction m_after(&p_after,   c_after_ptr,  0);
            predict_particle_motion(m_before, t1_step, &tables);
            predict_particle_motion(m_after,  t1_step, &tables);
            dx0 = (double)m_after.pos()[0] - (double)m_before.pos()[0];
            dx1 = (double)m_after.pos()[1] - (double)m_before.pos()[1];
            dx2 = (double)m_after.pos()[2] - (double)m_before.pos()[2];
#endif
            NEAREST_XYZ(dx0, dx1, dx2, -1);
            const double dx_pm[3] = {dx0, dx1, dx2};
            WsResidual &r = yr[i];
            for(int d = 0; d < 3; ++d) {
                const double dv_pm = (double)dvel[d];
                r.v_exp[d]    += dv_pm;
                r.v_pm_abs[d] += fabs(dv_pm);
                r.x_und[d]    += dx_pm[d];
                r.x_abs[d]    += fabs(dx_pm[d]);
            }
        }
    }
    g_wss.wall_pm_track_s += (MPI_Wtime() - t_start);
#else
    (void)dt_gravkick;
#endif
}

#if ML_ANY_GRAVITY_ACTIVE && !defined(BOX_SHEARING)
struct WsPotBoxWrap {
    double hx = 0.0, sx = 0.0, hy = 0.0, sy = 0.0, hz = 0.0, sz = 0.0;
    bool px = false, py = false, pz = false;
    KOKKOS_INLINE_FUNCTION void wrap(double &dx, double &dy, double &dz) const {
        if(py) {dy = (dy > hy) ? (dy - sy) : ((dy < -hy) ? (dy + sy) : dy);}
        if(px) {dx = (dx > hx) ? (dx - sx) : ((dx < -hx) ? (dx + sx) : dx);}
        if(pz) {dz = (dz > hz) ? (dz - sz) : ((dz < -hz) ? (dz + sz) : dz);}
    }
};

struct WsPotCntVal {
    long long n_all, n_in;
    int first_all, first_in, min_bin;
    KOKKOS_INLINE_FUNCTION WsPotCntVal()
        : n_all(0), n_in(0), first_all(0x7fffffff), first_in(0x7fffffff), min_bin(TIMEBINS) {}
    KOKKOS_INLINE_FUNCTION void operator+=(const WsPotCntVal &rhs) {
        n_all += rhs.n_all;
        n_in  += rhs.n_in;
        if(rhs.first_all < first_all) {first_all = rhs.first_all;}
        if(rhs.first_in  < first_in)  {first_in  = rhs.first_in;}
        if(rhs.min_bin   < min_bin)   {min_bin   = rhs.min_bin;}
    }
};

struct WsPotComVal {
    double c0, c1, c2, c3, c5, c6, c7, c8;
    KOKKOS_INLINE_FUNCTION WsPotComVal()
        : c0(0.0), c1(0.0), c2(0.0), c3(0.0), c5(0.0), c6(0.0), c7(0.0), c8(0.0) {}
    KOKKOS_INLINE_FUNCTION void operator+=(const WsPotComVal &r) {
        c0 += r.c0; c1 += r.c1; c2 += r.c2; c3 += r.c3;
        c5 += r.c5; c6 += r.c6; c7 += r.c7; c8 += r.c8;
    }
};

struct WsPotExtVal {
    int idx[7];
    double val[7];
    KOKKOS_INLINE_FUNCTION WsPotExtVal() {
        for(int e = 0; e < 7; ++e) {idx[e] = -1;}
        val[0] = 1.0e300; val[1] = -1.0e300;
        val[2] = 1.0e300; val[3] = -1.0e300;
        val[4] = 1.0e300; val[5] = -1.0e300;
        val[6] = -1.0;
    }
    KOKKOS_INLINE_FUNCTION void operator+=(const WsPotExtVal &r) {
        for(int e = 0; e < 7; ++e) {
            if(r.idx[e] < 0) {continue;}
            const bool is_min = (e == 0 || e == 2 || e == 4);
            const bool better = (idx[e] < 0) ||
                (is_min ? (r.val[e] < val[e]) : (r.val[e] > val[e])) ||
                (r.val[e] == val[e] && r.idx[e] < idx[e]);
            if(better) {val[e] = r.val[e]; idx[e] = r.idx[e];}
        }
    }
};
#endif

static bool ws_any_l0_slot_deployable_now(integertime t0, bool pm_synced_t0, integertime ti_pm_nat_t0)
{
    const integertime dti_top = g_wss.ro_dti_top;
    for(int op = 0; op < WS_N_OPS_L0; ++op) {
        if(g_wss.op_id[op] < 0) {continue;}
        for(int k = 0; k < WS_NK_ALL; ++k) {
            const int K = WS_K_LIST[k];
            if(K >= 2) {
                if(!pm_synced_t0) {continue;}
                if(dti_top > 0) {
                    if(dti_top > TIMEBASE / (integertime)K) {continue;}
                    const integertime dti_macro = (integertime)K * dti_top;
                    if((t0 % dti_macro) != 0) {continue;}
#ifdef PMGRID
                    if(ti_pm_nat_t0 < dti_top || ti_pm_nat_t0 > dti_macro || (dti_macro % ti_pm_nat_t0) != 0) {continue;}
#endif
                }
            } else {
#ifdef PMGRID
                if(dti_top > 0) {
                    const bool pm_ok = (pm_synced_t0 && ti_pm_nat_t0 == dti_top) ||
                                       (!pm_synced_t0 && All.PM_Ti_endstep > t0 + dti_top);
                    if(!pm_ok) {continue;}
                }
#endif
            }
            const int sl = ws_op_slot_for_k(op, k);
            if(sl < 0) {continue;}
            uint64_t pgen = 0, pcm = 0, ptok = 0;
            if(ml_schema_dag::get_slot_published_info(g_wss.op_id[op], sl, pgen, pcm, ptok) &&
               pgen > 0 && pcm != 0ULL && !ws_slot_is_retired(op, k, pgen)) {
                return true;
            }
        }
    }
    return false;
}

void ml_whole_state_before_find_timesteps(double dt_disp)
{
    if(g_ml_whole_state_mode_param < 2) {return;}
    g_wss.ro_valid_this_step    = false;
    g_wss.ro_deferred_to_native = false;
    g_wss.req_strata_valid_this_step = false;
    g_wss.l1_ro_valid_this_step = false;
    g_wss.l1_ro_deferred_to_native = false;

    if(Flag_FullStep == 0) {
        if(!g_wss.macro_active && !g_wss.l1_active && !g_wss.modeb.staged) {
            g_wss.last_substep_wtime  = MPI_Wtime();
            g_wss.last_substep_psteps = (double)GlobNumForceUpdate;
            g_wss.last_substep_n_act  = (long long)GlobNumForceUpdate;
        }
        ws_l1_before_find_timesteps(dt_disp);
        return;
    }

    if(g_wss.macro_active || g_wss.l1_active) {return;} /* interior/endpoint of active window */

    /* Run cheap collective gates FIRST before any O(N) work (zero compile-time physics refusals). */
    if(g_wss.parity_failed || g_wss.pending_audit.active || g_wss.l1_pending_audit.active) {return;}
    if(!ws_mutually_exclusive_clear()) {return;}
    if(!ws_check_ram_gate_nbuf1()) {return;}
    ws_init_partner_layout();

    const integertime t0 = All.Ti_Current;
#ifdef PMGRID
    g_wss.pm_synced_at_t0 = (All.PM_Ti_endstep == t0);
    g_wss.ti_pm_nat_at_t0 = g_wss.pm_synced_at_t0
        ? compute_pm_ti_step(dt_disp, All.Timebase_interval, All.PM_Ti_begstep, All.PM_Ti_endstep, t0, TimeBinActive, false)
        : 0;
#else
    g_wss.pm_synced_at_t0 = true;
    g_wss.ti_pm_nat_at_t0 = 0;
#endif

    const long long next_ro_step = g_wss.parity_checked_steps + 1;
    const bool need_parity = (next_ro_step <= 3) || ((next_ro_step % 32) == 0);
    int can_defer_loc = (g_ml_whole_state_mode_param == 2 && !need_parity &&
                         !ws_any_l0_slot_deployable_now(t0, g_wss.pm_synced_at_t0, g_wss.ti_pm_nat_at_t0)) ? 1 : 0;
    int can_defer_glob = 0;
    MPI_Allreduce(&can_defer_loc, &can_defer_glob, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(can_defer_glob != 0) {
#ifdef SUPER_TIMESTEP_DIFFUSION
        {
            int all_sts_boundary_loc = 1;
            for(int i = 0; i < N_gas; ++i) {
                if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
                if(CellP[i].Super_Timestep_j != 0) {all_sts_boundary_loc = 0; break;}
            }
            int all_sts_boundary_glob = 0;
            MPI_Allreduce(&all_sts_boundary_loc, &all_sts_boundary_glob, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            g_wss.sts_boundary_at_t0 = (all_sts_boundary_glob != 0);
        }
#endif
        g_wss.ro_deferred_to_native = true;
        return;
    }

    if(!ws_run_readonly_native_bins(dt_disp)) {return;}
#ifdef SUPER_TIMESTEP_DIFFUSION
    /* Cache super-step cycle boundary & minimum native gas step BEFORE blocked_t0 return so both
     * deployment and post-find_timesteps capture read consistent t_0 values. */
    {
        integertime min_gas_ro_ti_loc = TIMEBASE;
        int all_sts_boundary_loc = 1;
        for(int i = 0; i < N_gas; ++i) {
            if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
            if(CellP[i].Super_Timestep_j != 0) {all_sts_boundary_loc = 0;}
            const integertime gti = g_wss.h_ro_ti[(size_t)i];
            if(gti > 0 && gti < min_gas_ro_ti_loc) {min_gas_ro_ti_loc = gti;}
        }
        int all_sts_boundary_glob = 0;
        MPI_Allreduce(&all_sts_boundary_loc, &all_sts_boundary_glob, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        long long min_gti_loc_ll = (long long)min_gas_ro_ti_loc;
        long long min_gti_glob_ll = 0;
        MPI_Allreduce(&min_gti_loc_ll, &min_gti_glob_ll, 1, MPI_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
        g_wss.sts_boundary_at_t0      = (all_sts_boundary_glob != 0);
        g_wss.sts_min_gas_ro_ti_at_t0 = (integertime)min_gti_glob_ll;
    }
#endif
    /* Suppress immediate retry at rolled-back t0, or while any capture/audit window is open
     * (keeping all training captures 100% pure-native across L0 and L1). */
    if(t0 == g_wss.blocked_t0 || ws_any_capture_or_audit_active()) {return;}
#ifdef SUPER_TIMESTEP_DIFFUSION
    if(!g_wss.sts_boundary_at_t0) {g_wss.sts_skip_cnt++; return;}
#endif

    const integertime dti_top = g_wss.ro_dti_top;
    const bool pm_synced_t0   = g_wss.pm_synced_at_t0;
    const integertime ti_pm_nat = g_wss.ti_pm_nat_at_t0;
    const bool classical_mode = (g_ml_whole_state_mode_param == 3);
    /* Exact collective bitmask of strata present in this step's inference particles so Mode 2
     * NEVER deploys a partially certified model onto an uncertified stratum and k_hi capture yields
     * test exact class presence rather than raw TotNumPart > TotN_gas. */
    const uint64_t req_strata_glob = classical_mode ? 0ULL : ws_compute_required_strata_mask(dti_top);
    if(!classical_mode) {
        g_wss.last_req_strata = req_strata_glob;
        g_wss.req_strata_valid_this_step = true;
    }

    /* Scale-free K=4, K=8, and K=16 pure-native capture unlock: once K_{k-1} has committed >=4 times
     * on a sufficiently long run, yield an aligned pure-native capture window when higher K is not yet
     * certified across present top-bin classes (initial attempt + bounded retries every 16 commits),
     * preventing higher K from being permanently starved by lower-K deployments. */
    if(g_ml_whole_state_mode_param == 2 && pm_synced_t0) {
        for(int k_hi = 2; k_hi < WS_NK_ALL; ++k_hi) {
            const int K_hi = WS_K_LIST[k_hi];
            const long long prev_c = g_wss.n_macro_commits[k_hi - 1];
            const bool retry_ok = (g_wss.hi_yield_cnt[k_hi] == 0LL) ||
                                  (g_wss.hi_yield_cnt[k_hi] < 4LL && prev_c >= g_wss.last_hi_yield_prev_c[k_hi] + 16LL);
            if(prev_c >= 4LL && prev_c != g_wss.last_hi_yield_prev_c[k_hi] && retry_ok &&
               dti_top <= TIMEBASE / (integertime)K_hi) {
                bool k_hi_ready = true;
                for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
                    const bool cls_present = ((ws_class_req_mask(req_strata_glob, cls) & 1ULL) != 0ULL);
                    if(!cls_present) {continue;}
                    const int sl_top = ws_op_slot_for_k(cls, k_hi);
                    uint64_t gen = 0, cm = 0, tok = 0;
                    const bool have = (g_wss.op_id[cls] >= 0 && sl_top >= 0) &&
                                      ml_schema_dag::get_slot_published_info(g_wss.op_id[cls], sl_top, gen, cm, tok) &&
                                      gen > 0 && !ws_slot_is_retired(cls, k_hi, gen) && ((cm & 1ULL) == 1ULL);
                    if(!have) {k_hi_ready = false; break;}
                }
                if(k_hi_ready) {continue;}
                const integertime dti_hi = (integertime)K_hi * dti_top;
                const integertime t1_hi  = t0 + dti_hi;
                const bool ok_hi = ((t0 % dti_hi) == 0) &&
                                   (All.Ti_nextoutput < 0 || t1_hi < All.Ti_nextoutput) &&
                                   (t1_hi <= TIMEBASE) &&
                                   ws_check_physical_step_bounds(t0, t1_hi, dt_disp);
#ifdef PMGRID
                const bool pm_hi = (ti_pm_nat >= dti_top && ti_pm_nat <= dti_hi && (dti_hi % ti_pm_nat) == 0);
#else
                const bool pm_hi = true;
#endif
                if(ok_hi && pm_hi) {
                    g_wss.last_hi_yield_prev_c[k_hi] = prev_c;
                    g_wss.hi_yield_cnt[k_hi]++;
                    return;
                }
            }
        }
    }

    /* Select highest certified (Mode 2) or admissible (Mode 3 classical control, K <= 4) power-of-two K */
    int chosen_k = -1;
    uint64_t chosen_cm[WS_N_CLASSES]{};
    for(int k = WS_NK_ALL - 1; k >= 0; --k) {
        const int K = WS_K_LIST[k];
        if(classical_mode && (K < 2 || K > 4)) {continue;}
        if(g_wss.n_full_steps_seen < g_wss.backoff_until_full_step[k]) {
            g_wss.backoff_skips[k]++;
            continue;
        }
        if(dti_top > TIMEBASE / (integertime)K) {continue;}
        const integertime dti_macro = (integertime)K * dti_top;
#ifdef SUPER_TIMESTEP_DIFFUSION
        if(!g_wss.sts_boundary_at_t0) {g_wss.sts_skip_cnt++; continue;}
        const bool sts_block_gas = (All.TotN_gas > 0 && dti_macro > g_wss.sts_min_gas_ro_ti_at_t0);
        if(K >= 2 && sts_block_gas) {g_wss.sts_skip_cnt++; continue;}
#else
        const bool sts_block_gas = false;
#endif
        const integertime t1 = t0 + dti_macro;
        /* Strictly forbid snapshot / ledger_output() writes inside [t0, t1] so rejected macro steps never emit output rows. */
        const bool ok_out = (All.Ti_nextoutput < 0 || t1 < All.Ti_nextoutput) && (t1 <= TIMEBASE);
        if((t0 % dti_macro) != 0 || !ok_out) {continue;}
        if(!ws_check_physical_step_bounds(t0, t1, dt_disp)) {continue;}
        if(K == 1) {
#ifdef PMGRID
            const bool pm_ok = (pm_synced_t0 && ti_pm_nat == dti_top) || (!pm_synced_t0 && All.PM_Ti_endstep > t1);
            if(!pm_ok) {continue;}
#endif
        } else {
            if(!pm_synced_t0) {continue;}
#ifdef PMGRID
            /* Match capture PM divisibility regime (>= dti_top and dividing dti_macro). */
            if(ti_pm_nat < dti_top || ti_pm_nat > dti_macro || (dti_macro % ti_pm_nat) != 0) {continue;}
#endif
        }
        if(!classical_mode) {
            if(req_strata_glob == 0ULL) {continue;}
            double w_anch_tot = 0.0, w_anch_cert = 0.0;
            uint64_t op_gen[WS_N_OPS_L0]{}, op_cm[WS_N_OPS_L0]{};
            uint64_t cls_cm[WS_N_CLASSES]{};
            for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
                const uint64_t req_c    = ws_class_req_mask(req_strata_glob, cls);
                const uint64_t anchor_c = req_c & 1ULL;
                if(req_c == 0ULL) {continue;}
                if(K >= 2) {
                    const double w_c = g_wss.last_sub_work[cls * WS_N_STRATA_CLASS];
                    if(anchor_c != 0ULL) {w_anch_tot += w_c;}
                    const int op_top = cls;
                    const int sl_top = ws_op_slot_for_k(op_top, k);
                    if(g_wss.op_id[op_top] >= 0 && sl_top >= 0) {
                        uint64_t gen = 0, cm = 0, tok = 0;
                        const bool have = ml_schema_dag::get_slot_published_info(g_wss.op_id[op_top], sl_top, gen, cm, tok) &&
                                          gen > 0 && !ws_slot_is_retired(op_top, k, gen);
                        if(have && (cm & 1ULL) == 1ULL && anchor_c != 0ULL) {
                            op_gen[op_top] = gen;
                            op_cm[op_top]  = 1ULL;
                            cls_cm[cls]   |= 1ULL;
                            w_anch_cert   += w_c;
                        }
                    }
                }
                const int op_sub = WS_N_CLASSES + cls;
                const int sl_sub = ws_op_slot_for_k(op_sub, k);
                if(!(cls == 1 && sts_block_gas) && sl_sub >= 0 && g_wss.op_id[op_sub] >= 0) {
                    uint64_t gen = 0, cm = 0, tok = 0;
                    const bool have = ml_schema_dag::get_slot_published_info(g_wss.op_id[op_sub], sl_sub, gen, cm, tok) &&
                                      gen > 0 && !ws_slot_is_retired(op_sub, k, gen);
                    if(have) {
                        const uint64_t sub_bits = ((cm & 0x7FULL) << 1) & req_c;
                        if(sub_bits != 0ULL) {
                            op_gen[op_sub] = gen;
                            op_cm[op_sub]  = cm & 0x7FULL;
                            cls_cm[cls]   |= sub_bits;
                        }
                    }
                }
            }
            /* For K>=2, admit whenever >=80% of top-bin anchor particles are certified (e.g. 99.997%
             * certified gas on STARFORGE is never deadlocked by 0.003% uncertified Hermite sinks, which
             * simply remain WS_OWN_NONE native). */
            const bool anchor_ok = (K == 1) || (w_anch_tot > 0.0 && w_anch_cert >= 0.80 * w_anch_tot);
            if(!anchor_ok || (cls_cm[0] == 0ULL && cls_cm[1] == 0ULL)) {continue;}
            if(K == 1) {
                /* Law 2 scale-free sub-step work gate: admit K=1 ONLY when certified sub-bins
                 * eliminate >= 50% of all sub-step particle-steps, preventing K=1 checkpoint/prop
                 * overhead when only a trivial outer sub-bin (e.g. jb=1 < 0.5% work) is certified. */
                double w_sub_tot = 0.0, w_sub_cert = 0.0;
                for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
                    for(int jb = 1; jb < WS_N_STRATA_CLASS; ++jb) {
                        const double w = g_wss.last_sub_work[cls * WS_N_STRATA_CLASS + jb];
                        w_sub_tot += w;
                        if((cls_cm[cls] & (1ULL << jb)) != 0ULL) {w_sub_cert += w;}
                    }
                }
                if(!(w_sub_tot > 0.0) || w_sub_cert < 0.50 * w_sub_tot) {continue;}
            }
            if(!ws_stratum_discard_gate_ok(k, cls_cm[0], cls_cm[1])) {continue;}
            for(int cls = 0; cls < WS_N_CLASSES; ++cls) {chosen_cm[cls] = cls_cm[cls];}
            for(int op = 0; op < WS_N_OPS_L0; ++op) {
                if(op_gen[op] > 0) {
                    g_wss.last_pub_gen[op][k]   = op_gen[op];
                    g_wss.last_cert_mask[op][k] = op_cm[op];
                }
            }
        }
        chosen_k = k;
        break;
    }
    if(chosen_k < 0) {return;}

    const int K = WS_K_LIST[chosen_k];
    const integertime dti_macro = (integertime)K * dti_top;
    int macro_bin = g_wss.ro_top_bin;
    for(int s = K; s > 1; s >>= 1) {macro_bin++;}
    if(macro_bin <= 0 || macro_bin >= TIMEBINS) {return;}

    g_wss.n_macro_attempts[chosen_k]++;

    if(!ws_eval_residuals_pre_move(chosen_k, dti_macro, dti_top, classical_mode, chosen_cm[0], chosen_cm[1])) {
        g_wss.n_macro_rej_pre[chosen_k]++;
        ws_note_slot_reject(chosen_k);
        return;
    }

    if(!ws_save_rollback_ckpt()) {
        g_wss.y_res_valid_n = 0;
        g_wss.promoted_mask.clear();
        ws_clear_k1_hermite_ids();
        g_wss.macro_all_promoted = false;
        g_wss.n_macro_rej_pre[chosen_k]++;
        ws_note_slot_reject(chosen_k);
        return;
    }
    g_wss.l0_ckpt_serial = g_wss.ckpt.save_serial;
    ws_compute_global_invariants(g_wss.m_tot_t0, g_wss.p_can_t0, g_wss.p_abs_t0,
                                 g_wss.e_tot_t0, g_wss.e_abs_t0);
    ghost_exchange_topology_stamp(&g_wss.topo_decomps_t0, &g_wss.topo_rearranges_t0);

    g_wss.deploy_audit_epoch++;
    ws_invalidate_all_open_captures();
    g_wss.l0_nested_prov.clear();
    g_wss.l0_audit_forced_this_window = ws_any_l1_suspended_gen();
    g_wss.macro_abort_pending         = false;
    g_wss.macro_local_mut_abort       = false;
    g_wss.macro_t0_wtime              = MPI_Wtime();
    g_wss.macro_active         = true;
    g_wss.macro_k_idx          = chosen_k;
    g_wss.macro_K              = K;
    g_wss.macro_bin            = macro_bin;
    g_wss.macro_dt_step        = dti_macro;
    g_wss.macro_t0             = t0;
    g_wss.macro_t1             = t0 + dti_macro;
    /* Mode 2 preserves native PM cadence so uncertified particles never have their PM clock
     * extended and capture/deploy share one identical PM operator; Mode 3 (classical all-promoted)
     * keeps K>=2 PM override. */
    g_wss.macro_override_pm       = classical_mode && (K >= 2);
    g_wss.macro_pm_expected_at_t1 = (ws_window_pm_step(K, pm_synced_t0, ti_pm_nat, dti_top) > 0);
    g_wss.exp_state_ready         = false;
    g_wss.macro_cert_mask[0]      = chosen_cm[0];
    g_wss.macro_cert_mask[1]      = chosen_cm[1];
    g_wss.macro_tot_numpart_t0    = All.TotNumPart;
    g_wss.macro_tot_ngas_t0       = All.TotN_gas;
    ws_sync_coexistence_overrides();
}

void ml_whole_state_after_find_timesteps_native(double dt_disp)
{
    if(g_ml_whole_state_mode_param < 2) {return;}
    if(Flag_FullStep == 0) {
        ws_l1_after_find_timesteps_native(dt_disp);
        return;
    }
    if(g_wss.macro_active || g_wss.l1_active) {return;}
    if(g_wss.ro_deferred_to_native) {
        int max_bin_loc = 0;
        if(NumPart > 0) {
            for(int b = TIMEBINS - 1; b > 0; --b) {
                if(TimeBinCount[b] > 0) {max_bin_loc = b; break;}
            }
        }
        int max_bin_glob = 0;
        MPI_Allreduce(&max_bin_loc, &max_bin_glob, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        g_wss.ro_top_bin         = max_bin_glob;
        g_wss.ro_dti_top         = (max_bin_glob > 0 && max_bin_glob < TIMEBINS)
                                 ? GET_INTEGERTIME_FROM_TIMEBIN(max_bin_glob) : 0;
        g_wss.ro_valid_this_step = (g_wss.ro_dti_top > 0);
        if(!g_wss.ro_valid_this_step) {
            g_wss.ro_deferred_to_native = false;
            return;
        }
#ifdef SUPER_TIMESTEP_DIFFUSION
        {
            integertime min_gas_ro_ti_loc = TIMEBASE;
            for(int i = 0; i < N_gas; ++i) {
                if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
                const int tb = (int)P[i].TimeBin;
                const integertime gti = (tb > 0 && tb < TIMEBINS) ? GET_INTEGERTIME_FROM_TIMEBIN(tb) : 0;
                if(gti > 0 && gti < min_gas_ro_ti_loc) {min_gas_ro_ti_loc = gti;}
            }
            long long min_gti_loc_ll = (long long)min_gas_ro_ti_loc;
            long long min_gti_glob_ll = 0;
            MPI_Allreduce(&min_gti_loc_ll, &min_gti_glob_ll, 1, MPI_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
            g_wss.sts_min_gas_ro_ti_at_t0 = (integertime)min_gti_glob_ll;
        }
#endif
        g_wss.parity_checked_steps++;
    } else {
        if(!g_wss.ro_valid_this_step) {
            g_wss.ro_deferred_to_native = false;
            return;
        }
        g_wss.parity_checked_steps++;
        if(g_wss.parity_checked_steps <= 3 || (g_wss.parity_checked_steps % 32) == 0) {
            const double t_par0 = MPI_Wtime();
            long long mis_loc = 0;
            long long sample_loc[4] = {-1, -1, -1, -1}; /* ID, Type, nat_bin, ro_bin */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:mis_loc)
#endif
            for(int i = 0; i < NumPart; ++i) {
                if((int)P[i].TimeBin != g_wss.h_ro_bins[(size_t)i]) {
#ifdef _OPENMP
#pragma omp critical
#endif
                    {
                        if(sample_loc[0] < 0) {
                            sample_loc[0] = (long long)P[i].ID;
                            sample_loc[1] = (long long)P[i].Type;
                            sample_loc[2] = (long long)P[i].TimeBin;
                            sample_loc[3] = (long long)g_wss.h_ro_bins[(size_t)i];
                        }
                    }
                    mis_loc++;
                }
            }
            long long mis_glob = 0;
            MPI_Allreduce(&mis_loc, &mis_glob, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
            g_wss.parity_mismatch_tot += mis_glob;
            if(mis_glob > 0) {
                g_wss.parity_failed = true;
                long long sample_glob[4]{};
                MPI_Allreduce(sample_loc, sample_glob, 4, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
                if(ThisTask == 0) {
                    printf("[ML_WS_STEP] PARITY_FAIL: step=%lld mismatches=%lld sample(ID=%lld Type=%lld nat_bin=%lld ro_bin=%lld) -- disabling macro-step admission.\n",
                           g_wss.parity_checked_steps, mis_glob,
                           sample_glob[0], sample_glob[1], sample_glob[2], sample_glob[3]);
                    fflush(stdout);
                }
            }
            g_wss.wall_ro_bins_s += (MPI_Wtime() - t_par0);
        }
    }

    if(g_ml_whole_state_mode_param == 2 && !g_wss.parity_failed) {
#if ML_ANY_GRAVITY_ACTIVE
        /* Seed or refresh Head::Potential on full steps over the dynamical L1 hierarchy
         * (0 < TimeBin < ro_top_bin, excluding top-bin halo/IGM), pre-subsampled to <= 65536
         * particles + 7 periodic displacement extrema per rank around full-cohort origin x0_s. */
        if(g_wss.op_id[WS_OP_L1_POT] >= 0 && g_wss.ro_top_bin > 0 && g_wss.ro_dti_top > 0) {
            const double t_pot_seed0 = MPI_Wtime();
            bool did_pot_seed = false;
            ws_sync_neural_pot_published_frame();
            const bool need_full_pot = (g_wss.l1_pot_last_pub_gen == 0ULL) ||
                                       !g_wss.l1_pot_frame_active.valid ||
                                       !g_wss.l1_pot_frame_active_is_full ||
                                       (g_wss.l1_pot_full_top_bin > 0 && g_wss.ro_top_bin > g_wss.l1_pot_full_top_bin) ||
                                       g_wss.l1_pot_retrain_needed;
            if(need_full_pot) {
                double snap_delta_p = (ThisTask == 0) ? DMAX(0.0, All.CPU_Sum[CPU_SNAPSHOT] - g_wss.cpu_snap_at_register) : 0.0;
                MPI_Bcast(&snap_delta_p, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
                const double ml_tot_p = g_wss.wall_ro_bins_s + g_wss.wall_prop_s + g_wss.wall_ckpt_s +
                                        g_wss.wall_item1_s + g_wss.wall_restore_s + g_wss.wall_capture_s +
                                        g_wss.wall_pm_track_s;
                const double exio_non_ml_p = DMAX(0.0, (MPI_Wtime() - g_wss.t_register_wtime) - snap_delta_p - ml_tot_p);
                const double steady_cap_p = DMAX(0.0, g_wss.wall_capture_s - std::min(g_wss.wall_cap_boot_s, WS_CAP_BOOT_MAX_S));
                double cap_t_p_loc[3] = {g_wss.wall_pot_seed_s, exio_non_ml_p, steady_cap_p};
                double cap_t_p_glob[3]{};
                MPI_Allreduce(cap_t_p_loc, cap_t_p_glob, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
                const bool bud_ok_full = ws_l1_cap_budget_allows(cap_t_p_glob[0], cap_t_p_glob[2], cap_t_p_glob[1],
                                                                 0.005, 0, 1, (g_wss.l1_pot_last_pub_gen == 0ULL));
                if(bud_ok_full) {
                    int pend_loc = ml_schema_dag::slot_has_pending_work(g_wss.op_id[WS_OP_L1_POT], 0) ? 1 : 0;
                    int pend_glob = 0;
                    MPI_Allreduce(&pend_loc, &pend_glob, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
                    if(pend_glob == 0) {
#if !defined(BOX_SHEARING)
                        const bool use_gpu_pot_seed = ws_can_run_gpu_inplace(NumPart);
#else
                        const bool use_gpu_pot_seed = false;
#endif
                        const int ro_top_bin_cap = g_wss.ro_top_bin;
                        long long n_elig_all_loc = 0, n_elig_in_loc = 0;
                        int first_all_loc = NumPart, first_in_loc = NumPart;
                        int min_bin_loc = TIMEBINS;
                        if(use_gpu_pot_seed) {
#if !defined(BOX_SHEARING)
                            const particle_data *kp = P;
                            WsPotCntVal cnt_res{};
                            Kokkos::parallel_reduce("ws_pot_seed_cnt_gpu", Kokkos::RangePolicy<int>(0, NumPart),
                                KOKKOS_LAMBDA(const int i, WsPotCntVal &acc) {
                                    if(kp[i].Mass <= 0.0) {return;}
#ifdef KETJU_REGULARIZATION
                                    if(kp[i].KetjuIntegrated != 0) {return;}
#endif
                                    const int tb = (int)kp[i].TimeBin;
                                    if(tb > 0 && tb < ro_top_bin_cap) {
                                        acc.n_all += 1;
                                        if(i < acc.first_all) {acc.first_all = i;}
                                        if(tb < acc.min_bin)  {acc.min_bin = tb;}
                                        if(tb < ro_top_bin_cap - 1) {
                                            acc.n_in += 1;
                                            if(i < acc.first_in) {acc.first_in = i;}
                                        }
                                    }
                                }, cnt_res);
                            n_elig_all_loc = cnt_res.n_all;
                            n_elig_in_loc  = cnt_res.n_in;
                            first_all_loc  = (cnt_res.first_all < NumPart) ? cnt_res.first_all : NumPart;
                            first_in_loc   = (cnt_res.first_in  < NumPart) ? cnt_res.first_in  : NumPart;
                            min_bin_loc    = cnt_res.min_bin;
#endif
                        } else {
                            gizmo_gpu_sync_all();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:n_elig_all_loc,n_elig_in_loc) reduction(min:first_all_loc,first_in_loc,min_bin_loc)
#endif
                            for(int i = 0; i < NumPart; ++i) {
                                if(P[i].Mass <= 0.0) {continue;}
#ifdef KETJU_REGULARIZATION
                                if(P[i].KetjuIntegrated != 0) {continue;}
#endif
                                const int tb = (int)P[i].TimeBin;
                                if(tb > 0 && tb < ro_top_bin_cap) {
                                    n_elig_all_loc++;
                                    if(i < first_all_loc) {first_all_loc = i;}
                                    if(tb < min_bin_loc)  {min_bin_loc = tb;}
                                    if(tb < ro_top_bin_cap - 1) {
                                        n_elig_in_loc++;
                                        if(i < first_in_loc) {first_in_loc = i;}
                                    }
                                }
                            }
                        }
                        long long nel_loc[2] = {n_elig_all_loc, n_elig_in_loc};
                        long long nel_glob[2]{};
                        int min_bin_glob = TIMEBINS;
                        MPI_Allreduce(nel_loc, nel_glob, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
                        MPI_Allreduce(&min_bin_loc, &min_bin_glob, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
                        /* On deep hierarchies (>= 3 active levels below ro_top_bin), particles in
                         * TimeBin == ro_top_bin - 1 can never enter an L1 substep (S >= 2 would
                         * require dti_l1 >= ro_dti_top); exclude them so outer-halo scales never
                         * dilute inner-cusp normalization (r0, a0) or training capacity. */
                        const bool use_inner_ceil = (min_bin_glob < TIMEBINS &&
                                                     (ro_top_bin_cap - min_bin_glob) >= 3 &&
                                                     nel_glob[1] >= 64);
                        const int pot_bin_ceil = use_inner_ceil ? (ro_top_bin_cap - 1) : ro_top_bin_cap;
                        const integertime pot_dti_ceil = (pot_bin_ceil > 0 && pot_bin_ceil < TIMEBINS)
                                                       ? GET_INTEGERTIME_FROM_TIMEBIN(pot_bin_ceil)
                                                       : g_wss.ro_dti_top;
                        const long long n_elig_loc  = use_inner_ceil ? n_elig_in_loc : n_elig_all_loc;
                        const long long n_elig_glob = use_inner_ceil ? nel_glob[1]   : nel_glob[0];
                        const int first_elig_loc    = use_inner_ceil ? first_in_loc  : first_all_loc;
                        if(n_elig_glob >= 2 && pot_dti_ceil > 0) {
                            auto is_l1_pot_elig = [&](int i) -> bool {
                                if(P[i].Mass <= 0.0) {return false;}
#ifdef KETJU_REGULARIZATION
                                if(P[i].KetjuIntegrated != 0) {return false;}
#endif
                                const int tb = (int)P[i].TimeBin;
                                return (tb > 0 && tb < pot_bin_ceil);
                            };
                            /* Compute full-cohort periodic origin x0 before thinning so retained extrema
                             * bound NEAREST_XYZ(Pos - x0) displacements across periodic boundaries. */
                            double anc_s[3] = {0.0, 0.0, 0.0};
                            int src_r_loc = (first_elig_loc < NumPart) ? ThisTask : NTask;
                            int src_r_glob = NTask;
                            MPI_Allreduce(&src_r_loc, &src_r_glob, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
                            if(src_r_glob < NTask) {
                                if(ThisTask == src_r_glob && first_elig_loc < NumPart) {
                                    if(use_gpu_pot_seed) {
                                        Kokkos::View<double*, Kokkos::DefaultExecutionSpace> d_anc("ws_pot_anc", 3);
                                        const particle_data *kp = P;
                                        const int fa = first_elig_loc;
                                        Kokkos::parallel_for("ws_pot_anc_gpu", Kokkos::RangePolicy<int>(0, 1),
                                            KOKKOS_LAMBDA(const int) {
                                                d_anc(0) = (double)kp[fa].Pos[0];
                                                d_anc(1) = (double)kp[fa].Pos[1];
                                                d_anc(2) = (double)kp[fa].Pos[2];
                                            });
                                        auto h_anc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_anc);
                                        anc_s[0] = h_anc(0); anc_s[1] = h_anc(1); anc_s[2] = h_anc(2);
                                    } else {
                                        anc_s[0] = (double)P[first_elig_loc].Pos[0];
                                        anc_s[1] = (double)P[first_elig_loc].Pos[1];
                                        anc_s[2] = (double)P[first_elig_loc].Pos[2];
                                    }
                                }
                                MPI_Bcast(anc_s, 3, MPI_DOUBLE, src_r_glob, MPI_COMM_WORLD);
                            }
                            double cloc_s[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                            if(use_gpu_pot_seed) {
#if !defined(BOX_SHEARING)
                                WsPotBoxWrap bw{};
#if defined(BOX_PERIODIC) && !(defined(BOX_REFLECT_X) || defined(BOX_OUTFLOW_X))
                                bw.px = true; bw.hx = boxHalf_X; bw.sx = boxSize_X;
#endif
#if defined(BOX_PERIODIC) && !(defined(BOX_REFLECT_Y) || defined(BOX_OUTFLOW_Y))
                                bw.py = true; bw.hy = boxHalf_Y; bw.sy = boxSize_Y;
#endif
#if defined(BOX_PERIODIC) && !(defined(BOX_REFLECT_Z) || defined(BOX_OUTFLOW_Z))
                                bw.pz = true; bw.hz = boxHalf_Z; bw.sz = boxSize_Z;
#endif
                                const particle_data *kp = P;
                                const double ax = anc_s[0], ay = anc_s[1], az = anc_s[2];
                                WsPotComVal com_res{};
                                Kokkos::parallel_reduce("ws_pot_seed_com_gpu", Kokkos::RangePolicy<int>(0, NumPart),
                                    KOKKOS_LAMBDA(const int i, WsPotComVal &acc) {
                                        if(kp[i].Mass <= 0.0) {return;}
#ifdef KETJU_REGULARIZATION
                                        if(kp[i].KetjuIntegrated != 0) {return;}
#endif
                                        const int tb = (int)kp[i].TimeBin;
                                        if(!(tb > 0 && tb < pot_bin_ceil)) {return;}
                                        double dx = (double)kp[i].Pos[0] - ax;
                                        double dy = (double)kp[i].Pos[1] - ay;
                                        double dz = (double)kp[i].Pos[2] - az;
                                        bw.wrap(dx, dy, dz);
                                        const double m = (double)kp[i].Mass;
                                        acc.c0 += m * dx; acc.c1 += m * dy; acc.c2 += m * dz; acc.c3 += m;
                                        const double ag0 = (double)kp[i].GravAccel[0];
                                        const double ag1 = (double)kp[i].GravAccel[1];
                                        const double ag2 = (double)kp[i].GravAccel[2];
                                        if(isfinite(ag0) && isfinite(ag1) && isfinite(ag2)) {
                                            const double wa2 = m * (ag0*ag0 + ag1*ag1 + ag2*ag2);
                                            if(isfinite(wa2) && wa2 > 0.0) {
                                                acc.c5 += wa2 * dx; acc.c6 += wa2 * dy; acc.c7 += wa2 * dz; acc.c8 += wa2;
                                            }
                                        }
                                    }, com_res);
                                cloc_s[0] = com_res.c0; cloc_s[1] = com_res.c1; cloc_s[2] = com_res.c2; cloc_s[3] = com_res.c3;
                                cloc_s[4] = com_res.c5; cloc_s[5] = com_res.c6; cloc_s[6] = com_res.c7; cloc_s[7] = com_res.c8;
#endif
                            } else {
                                double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
                                double c5 = 0.0, c6 = 0.0, c7 = 0.0, c8 = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:c0,c1,c2,c3,c5,c6,c7,c8)
#endif
                                for(int i = 0; i < NumPart; ++i) {
                                    if(!is_l1_pot_elig(i)) {continue;}
                                    double dx = (double)P[i].Pos[0] - anc_s[0];
                                    double dy = (double)P[i].Pos[1] - anc_s[1];
                                    double dz = (double)P[i].Pos[2] - anc_s[2];
                                    NEAREST_XYZ(dx, dy, dz, -1);
                                    const double m = (double)P[i].Mass;
                                    c0 += m * dx; c1 += m * dy; c2 += m * dz; c3 += m;
                                    double ag[3];
                                    const gas_cell_data *ci = (P[i].Type == 0 && CellP != nullptr && i < N_gas) ? &CellP[i] : nullptr;
                                    if(ws_extract_grav_sr_part(P[i], ci, ag)) {
                                        const double wa2 = m * (ag[0]*ag[0] + ag[1]*ag[1] + ag[2]*ag[2]);
                                        if(std::isfinite(wa2) && wa2 > 0.0) {
                                            c5 += wa2 * dx; c6 += wa2 * dy; c7 += wa2 * dz; c8 += wa2;
                                        }
                                    }
                                }
                                cloc_s[0] = c0; cloc_s[1] = c1; cloc_s[2] = c2; cloc_s[3] = c3;
                                cloc_s[4] = c5; cloc_s[5] = c6; cloc_s[6] = c7; cloc_s[7] = c8;
                            }
                            double cglob_s[8]{};
                            MPI_Allreduce(cloc_s, cglob_s, 8, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                            double x0_s[3] = {anc_s[0], anc_s[1], anc_s[2]};
                            if(cglob_s[7] > 0.0 && std::isfinite(cglob_s[7])) {
                                x0_s[0] = anc_s[0] + cglob_s[4] / cglob_s[7];
                                x0_s[1] = anc_s[1] + cglob_s[5] / cglob_s[7];
                                x0_s[2] = anc_s[2] + cglob_s[6] / cglob_s[7];
                            } else if(cglob_s[3] > 0.0 && std::isfinite(cglob_s[3])) {
                                x0_s[0] = anc_s[0] + cglob_s[0] / cglob_s[3];
                                x0_s[1] = anc_s[1] + cglob_s[1] / cglob_s[3];
                                x0_s[2] = anc_s[2] + cglob_s[2] / cglob_s[3];
                            }
                            {
                                Vec3<MyDouble> x0_w{(MyDouble)x0_s[0], (MyDouble)x0_s[1], (MyDouble)x0_s[2]};
                                (void)box_wrap_position_to_primary_image(x0_w);
                                x0_s[0] = (double)x0_w[0]; x0_s[1] = (double)x0_w[1]; x0_s[2] = (double)x0_w[2];
                            }
                            std::vector<int> pot_idx;
                            int ext_i[7] = {-1, -1, -1, -1, -1, -1, -1};
                            if(use_gpu_pot_seed) {
#if !defined(BOX_SHEARING)
                                /* GPU-side strided selection (<= 65536 samples) + 7 periodic extrema */
                                const int kPotCap = 65536;
                                const long long stride = std::max(1LL, (n_elig_loc + (long long)(kPotCap - 1)) / (long long)kPotCap);
                                WsPotBoxWrap bw{};
#if defined(BOX_PERIODIC) && !(defined(BOX_REFLECT_X) || defined(BOX_OUTFLOW_X))
                                bw.px = true; bw.hx = boxHalf_X; bw.sx = boxSize_X;
#endif
#if defined(BOX_PERIODIC) && !(defined(BOX_REFLECT_Y) || defined(BOX_OUTFLOW_Y))
                                bw.py = true; bw.hy = boxHalf_Y; bw.sy = boxSize_Y;
#endif
#if defined(BOX_PERIODIC) && !(defined(BOX_REFLECT_Z) || defined(BOX_OUTFLOW_Z))
                                bw.pz = true; bw.hz = boxHalf_Z; bw.sz = boxSize_Z;
#endif
                                const particle_data *kp = P;
                                const double cx0 = x0_s[0], cy0 = x0_s[1], cz0 = x0_s[2];
                                Kokkos::View<int*, Kokkos::DefaultExecutionSpace> d_out("ws_pot_out", kPotCap);
                                /* 1. Zero-atomic parallel_reduce for the 7 periodic extrema. */
                                WsPotExtVal ext_res{};
                                Kokkos::parallel_reduce("ws_pot_seed_ext_gpu", Kokkos::RangePolicy<int>(0, NumPart),
                                    KOKKOS_LAMBDA(const int i, WsPotExtVal &acc) {
                                        if(kp[i].Mass <= 0.0) {return;}
#ifdef KETJU_REGULARIZATION
                                        if(kp[i].KetjuIntegrated != 0) {return;}
#endif
                                        const int tb = (int)kp[i].TimeBin;
                                        if(!(tb > 0 && tb < pot_bin_ceil)) {return;}
                                        double dx = (double)kp[i].Pos[0] - cx0;
                                        double dy = (double)kp[i].Pos[1] - cy0;
                                        double dz = (double)kp[i].Pos[2] - cz0;
                                        bw.wrap(dx, dy, dz);
                                        const double r = sqrt(dx * dx + dy * dy + dz * dz);
                                        if(acc.idx[0] < 0 || dx < acc.val[0] || (dx == acc.val[0] && i < acc.idx[0])) {acc.val[0] = dx; acc.idx[0] = i;}
                                        if(acc.idx[1] < 0 || dx > acc.val[1] || (dx == acc.val[1] && i < acc.idx[1])) {acc.val[1] = dx; acc.idx[1] = i;}
                                        if(acc.idx[2] < 0 || dy < acc.val[2] || (dy == acc.val[2] && i < acc.idx[2])) {acc.val[2] = dy; acc.idx[2] = i;}
                                        if(acc.idx[3] < 0 || dy > acc.val[3] || (dy == acc.val[3] && i < acc.idx[3])) {acc.val[3] = dy; acc.idx[3] = i;}
                                        if(acc.idx[4] < 0 || dz < acc.val[4] || (dz == acc.val[4] && i < acc.idx[4])) {acc.val[4] = dz; acc.idx[4] = i;}
                                        if(acc.idx[5] < 0 || dz > acc.val[5] || (dz == acc.val[5] && i < acc.idx[5])) {acc.val[5] = dz; acc.idx[5] = i;}
                                        if(isfinite(r) && (acc.idx[6] < 0 || r > acc.val[6] || (r == acc.val[6] && i < acc.idx[6]))) {acc.val[6] = r; acc.idx[6] = i;}
                                    }, ext_res);
                                /* 2. Zero-atomic deterministic parallel_scan for exact ascending strided selection. */
                                long long total_elig_scan = 0;
                                Kokkos::parallel_scan("ws_pot_seed_sel_gpu", Kokkos::RangePolicy<int>(0, NumPart),
                                    KOKKOS_LAMBDA(const int i, long long &update, const bool final_pass) {
                                        bool elig = (kp[i].Mass > 0.0);
#ifdef KETJU_REGULARIZATION
                                        if(kp[i].KetjuIntegrated != 0) {elig = false;}
#endif
                                        if(elig) {
                                            const int tb = (int)kp[i].TimeBin;
                                            if(!(tb > 0 && tb < pot_bin_ceil)) {elig = false;}
                                        }
                                        const long long s_idx = update;
                                        if(elig) {
                                            if(final_pass && (s_idx % stride) == 0LL) {
                                                const long long pos = s_idx / stride;
                                                if(pos >= 0 && pos < (long long)kPotCap) {d_out((int)pos) = i;}
                                            }
                                            update += 1LL;
                                        }
                                    }, total_elig_scan);
                                const long long n_out_ll = (total_elig_scan > 0) ? ((total_elig_scan + stride - 1LL) / stride) : 0LL;
                                const int n_out = (int)std::min(n_out_ll, (long long)kPotCap);
                                pot_idx.resize((size_t)std::max(0, n_out));
                                if(n_out > 0) {
                                    auto h_out = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(d_out, std::make_pair(0, n_out)));
                                    for(int q = 0; q < n_out; ++q) {pot_idx[(size_t)q] = h_out(q);}
                                }
                                for(int e = 0; e < 7; ++e) {ext_i[e] = ext_res.idx[e];}
#endif
                            } else {
                                /* Ceiling division guarantees <= 65536 strided samples plus 7 periodic extrema. */
                                const long long stride = std::max(1LL, (n_elig_loc + 65535LL) / 65536LL);
                                pot_idx.reserve((size_t)std::min(n_elig_loc, 65536LL) + 8u);
                                double ext_v[7] = {1.0e300, -1.0e300, 1.0e300, -1.0e300, 1.0e300, -1.0e300, -1.0};
#ifdef _OPENMP
#pragma omp parallel
                                {
                                    int lext_i[7] = {-1, -1, -1, -1, -1, -1, -1};
                                    double lext_v[7] = {1.0e300, -1.0e300, 1.0e300, -1.0e300, 1.0e300, -1.0e300, -1.0};
#pragma omp for schedule(static) nowait
                                    for(int i = 0; i < NumPart; ++i) {
                                        if(!is_l1_pot_elig(i)) {continue;}
                                        double dx = (double)P[i].Pos[0] - x0_s[0];
                                        double dy = (double)P[i].Pos[1] - x0_s[1];
                                        double dz = (double)P[i].Pos[2] - x0_s[2];
                                        NEAREST_XYZ(dx, dy, dz, -1);
                                        const double r = sqrt(dx * dx + dy * dy + dz * dz);
                                        if(dx < lext_v[0]) {lext_v[0] = dx; lext_i[0] = i;}
                                        if(dx > lext_v[1]) {lext_v[1] = dx; lext_i[1] = i;}
                                        if(dy < lext_v[2]) {lext_v[2] = dy; lext_i[2] = i;}
                                        if(dy > lext_v[3]) {lext_v[3] = dy; lext_i[3] = i;}
                                        if(dz < lext_v[4]) {lext_v[4] = dz; lext_i[4] = i;}
                                        if(dz > lext_v[5]) {lext_v[5] = dz; lext_i[5] = i;}
                                        if(std::isfinite(r) && r > lext_v[6]) {lext_v[6] = r; lext_i[6] = i;}
                                    }
#pragma omp critical
                                    {
                                        if(lext_i[0] >= 0 && (ext_i[0] < 0 || lext_v[0] < ext_v[0] || (lext_v[0] == ext_v[0] && lext_i[0] < ext_i[0]))) {ext_v[0] = lext_v[0]; ext_i[0] = lext_i[0];}
                                        if(lext_i[1] >= 0 && (ext_i[1] < 0 || lext_v[1] > ext_v[1] || (lext_v[1] == ext_v[1] && lext_i[1] < ext_i[1]))) {ext_v[1] = lext_v[1]; ext_i[1] = lext_i[1];}
                                        if(lext_i[2] >= 0 && (ext_i[2] < 0 || lext_v[2] < ext_v[2] || (lext_v[2] == ext_v[2] && lext_i[2] < ext_i[2]))) {ext_v[2] = lext_v[2]; ext_i[2] = lext_i[2];}
                                        if(lext_i[3] >= 0 && (ext_i[3] < 0 || lext_v[3] > ext_v[3] || (lext_v[3] == ext_v[3] && lext_i[3] < ext_i[3]))) {ext_v[3] = lext_v[3]; ext_i[3] = lext_i[3];}
                                        if(lext_i[4] >= 0 && (ext_i[4] < 0 || lext_v[4] < ext_v[4] || (lext_v[4] == ext_v[4] && lext_i[4] < ext_i[4]))) {ext_v[4] = lext_v[4]; ext_i[4] = lext_i[4];}
                                        if(lext_i[5] >= 0 && (ext_i[5] < 0 || lext_v[5] > ext_v[5] || (lext_v[5] == ext_v[5] && lext_i[5] < ext_i[5]))) {ext_v[5] = lext_v[5]; ext_i[5] = lext_i[5];}
                                        if(lext_i[6] >= 0 && (ext_i[6] < 0 || lext_v[6] > ext_v[6] || (lext_v[6] == ext_v[6] && lext_i[6] < ext_i[6]))) {ext_v[6] = lext_v[6]; ext_i[6] = lext_i[6];}
                                    }
                                }
                                long long seen_elig = 0;
                                for(int i = 0; i < NumPart; ++i) {
                                    if(!is_l1_pot_elig(i)) {continue;}
                                    if((seen_elig % stride) == 0) {pot_idx.push_back(i);}
                                    seen_elig++;
                                }
#else
                                long long seen_elig = 0;
                                for(int i = 0; i < NumPart; ++i) {
                                    if(!is_l1_pot_elig(i)) {continue;}
                                    if((seen_elig % stride) == 0) {pot_idx.push_back(i);}
                                    seen_elig++;
                                    double dx = (double)P[i].Pos[0] - x0_s[0];
                                    double dy = (double)P[i].Pos[1] - x0_s[1];
                                    double dz = (double)P[i].Pos[2] - x0_s[2];
                                    NEAREST_XYZ(dx, dy, dz, -1);
                                    const double r = sqrt(dx * dx + dy * dy + dz * dz);
                                    if(dx < ext_v[0]) {ext_v[0] = dx; ext_i[0] = i;}
                                    if(dx > ext_v[1]) {ext_v[1] = dx; ext_i[1] = i;}
                                    if(dy < ext_v[2]) {ext_v[2] = dy; ext_i[2] = i;}
                                    if(dy > ext_v[3]) {ext_v[3] = dy; ext_i[3] = i;}
                                    if(dz < ext_v[4]) {ext_v[4] = dz; ext_i[4] = i;}
                                    if(dz > ext_v[5]) {ext_v[5] = dz; ext_i[5] = i;}
                                    if(std::isfinite(r) && r > ext_v[6]) {ext_v[6] = r; ext_i[6] = i;}
                                }
#endif
                            }
                            for(int e = 0; e < 7; ++e) {
                                if(ext_i[e] >= 0 && std::find(pot_idx.begin(), pot_idx.end(), ext_i[e]) == pot_idx.end()) {
                                    pot_idx.push_back(ext_i[e]);
                                }
                            }
                            long long np_seed_loc = (long long)pot_idx.size(), np_seed_glob = 0;
                            MPI_Allreduce(&np_seed_loc, &np_seed_glob, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
                            if(np_seed_glob >= 64) {
                                g_wss.l1_pot_accum_rows = 0;
                                g_wss.l1_pot_accum_ti0  = -1;
                            }
                            if(np_seed_glob >= 2) {
                                ws_submit_live_neural_pot_samples(pot_idx, pot_dti_ceil, x0_s);
                                did_pot_seed = true;
                            }
                        }
                    }
                }
            }
            const double dt_ps = MPI_Wtime() - t_pot_seed0;
            if(did_pot_seed && !g_wss.pot_boot_cap_recorded) {
                g_wss.wall_cap_boot_s += dt_ps;
                g_wss.pot_boot_cap_recorded = true;
            }
            g_wss.wall_capture_s  += dt_ps;
            g_wss.wall_pot_seed_s += dt_ps;
        }
#endif
        ws_open_capture_slots(dt_disp);
    }
    g_wss.ro_deferred_to_native = false;
}

bool ml_whole_state_after_drift_apply_item1(void)
{
    /* Collectively reduce any rank-local pre-drift slot mutations before inspecting abort flags. */
    ws_sync_local_mut_aborts_collective();
    /* Handle deferred interior topology/state abort flags first (triggered from void kick/mutation hooks). */
    if((g_wss.l1_active && g_wss.l1_abort_pending) || (g_wss.macro_active && g_wss.macro_abort_pending)) {
        if(g_wss.l1_active && g_wss.l1_abort_pending && g_wss.l1_s_idx >= 0 && g_wss.l1_s_idx < WS_NL1) {
            g_wss.l1_rej_item1[g_wss.l1_s_idx]++;
            ws_note_l1_slot_reject(g_wss.l1_s_idx);
        }
        if(g_wss.macro_active && g_wss.macro_abort_pending && g_wss.macro_k_idx >= 0 && g_wss.macro_k_idx < WS_NK_ALL) {
            g_wss.n_macro_rej_item1[g_wss.macro_k_idx]++;
            ws_note_slot_reject(g_wss.macro_k_idx);
        }
        if(!ws_restore_rollback_ckpt(g_wss.macro_active ? g_wss.l0_ckpt_serial : g_wss.l1_ckpt_serial)) {
            gizmo_request_controlled_stop(90001099, "ml_whole_state_step: rollback ckpt restore failed", __FILE__, __LINE__, __FUNCTION__);
        }
        return false;
    }

    /* Apply L1 Item-1 first if L1 reached its endpoint (disjoint from L0 promoted particles even when l1_t1 == macro_t1). */
    g_wss.last_item1_needs_tree_rebuild = false;
    if(g_wss.l1_active && All.Ti_Current >= g_wss.l1_t1) {
        if(!ws_l1_after_drift_apply_item1()) {return false;}
    }

    if(!g_wss.macro_active || All.Ti_Current < g_wss.macro_t1) {return true;}
    g_wss.last_item1_needs_tree_rebuild = true;
    const double t_start = MPI_Wtime();

    const bool classical_mode = (g_ml_whole_state_mode_param == 3);
    int ok_loc = (All.Ti_Current == g_wss.macro_t1 &&
                  ws_check_topo_collective(g_wss.topo_decomps_t0, g_wss.topo_rearranges_t0) &&
                  (classical_mode || (g_wss.y_res_valid_n == NumPart && (int)g_wss.y_res_host.size() >= NumPart)) &&
                  (int)g_wss.promoted_mask.size() == NumPart) ? 1 : 0;
#ifdef PMGRID
    if(g_wss.macro_pm_expected_at_t1 && All.PM_Ti_endstep != g_wss.macro_t1) {ok_loc = 0;}
#endif

    if(ok_loc) {
#ifdef HERMITE_INTEGRATION
        g_wss.l0_hermite_epoch = ws_alloc_hermite_epoch();
#endif
        const WsPartnerLayout pl = g_wss.partners;
        const double v_rel_tol   = 64.0 * std::numeric_limits<double>::epsilon();
        const int    macro_bin   = g_wss.macro_bin;
        const integertime macro_t0 = g_wss.macro_t0;
        const bool   exp_ready   = g_wss.exp_state_ready;
        const double min_u       = All.MinEgySpec;
        const double dc0 = DomainCorner[0], dc1 = DomainCorner[1], dc2 = DomainCorner[2], dlen = DomainLen;
#ifdef HERMITE_INTEGRATION
        const uint64_t l0_he = g_wss.l0_hermite_epoch;
#endif
#ifdef PM_PLACEHIGHRESREGION
        const double xmin_hr0 = All.Xmintot[1][0], xmin_hr1 = All.Xmintot[1][1], xmin_hr2 = All.Xmintot[1][2];
        const double xmax_hr0 = All.Xmaxtot[1][0], xmax_hr1 = All.Xmaxtot[1][1], xmax_hr2 = All.Xmaxtot[1][2];
#endif
        int loop_ok = 1;
        int outgrown_loc = 0;
        long long ext_comp_loc = 0;

        const bool use_gpu_it1 = ws_can_run_gpu_inplace(NumPart) &&
                                 g_wss.promoted_mask.is_shared() &&
                                 (classical_mode || g_wss.y_res_host.is_shared());
        if(use_gpu_it1) {
            particle_data    *kp = P;
            gas_cell_data    *kc = CellP;
            const uint8_t    *pm = g_wss.promoted_mask.data();
            const WsResidual *yr = classical_mode ? nullptr : g_wss.y_res_host.data();
            const int ngas = N_gas;
            WsItem1Reduce ired{};
            GIZMO_GPU_ENSURE_ALL_FRESH();
            Kokkos::parallel_reduce("ws_item1_gpu", Kokkos::RangePolicy<int>(0, NumPart),
                KOKKOS_LAMBDA(const int i, WsItem1Reduce &acc) {
                    const bool is_l0_member = (pm[i] == WS_OWN_ACTIVE) &&
                                              (kp[i].Mass > 0.0) &&
                                              (kp[i].TimeBin == macro_bin) &&
                                              (kp[i].Ti_begstep == macro_t0);
                    bool skip_item1 = classical_mode || !is_l0_member;
#ifdef KETJU_REGULARIZATION
                    if(kp[i].KetjuIntegrated != 0) {skip_item1 = true;}
#endif
                    if(!skip_item1 && yr != nullptr) {
                        const WsResidual &r = yr[i];
                        bool row_ok = true;
                        bool any_ext = false;
                        double dx_ext[3] = {0.0, 0.0, 0.0};
                        if(exp_ready) {
                            const double x0_live = (double)kp[i].Pos[0];
                            const double x1_live = (double)kp[i].Pos[1];
                            const double x2_live = (double)kp[i].Pos[2];
                            if(!isfinite(x0_live) || !isfinite(x1_live) || !isfinite(x2_live)) {
                                acc.loop_ok = 0;
                                return;
                            }
                            double ddx = x0_live - r.x_und[0];
                            double ddy = x1_live - r.x_und[1];
                            double ddz = x2_live - r.x_und[2];
                            NEAREST_XYZ(ddx, ddy, ddz, -1);
                            const double d_raw[3] = {ddx, ddy, ddz};
                            const double x_live_a[3] = {x0_live, x1_live, x2_live};
                            for(int d = 0; d < 3; ++d) {
                                const double xs1 = DMAX(fabs(x_live_a[d]), fabs(r.x_und[d]));
                                const double x_scale = DMAX(xs1, r.x_abs[d]);
                                if(fabs(d_raw[d]) > v_rel_tol * x_scale) {
                                    dx_ext[d] = d_raw[d];
                                    any_ext = true;
                                }
                            }
                        }
                        double dv_corr[3] = {0.0, 0.0, 0.0};
                        for(int d = 0; d < 3; ++d) {
                            const double v_live = (double)kp[i].Vel[d];
                            if(!isfinite(v_live) || !isfinite(r.x_tgt[d]) || !isfinite(r.v_tgt[d])) {
                                row_ok = false;
                                break;
                            }
                            double dv_ext = 0.0;
                            if(exp_ready) {
                                const double vs1 = DMAX(fabs(v_live), fabs(r.v_exp[d]));
                                const bool v_changed = (r.v_pm_abs[d] == 0.0)
                                    ? (v_live != r.v_exp[d])
                                    : (fabs(v_live - r.v_exp[d]) > v_rel_tol * DMAX(vs1, r.v_pm_abs[d]));
                                if(v_changed) {
                                    dv_ext = v_live - r.v_exp[d];
                                    any_ext = true;
                                }
                            }
                            const double x_final = r.x_tgt[d] + dx_ext[d];
                            const double v_final = r.v_tgt[d] + dv_ext;
                            if(!isfinite(x_final) || !isfinite(v_final)) {row_ok = false; break;}
                            dv_corr[d] = v_final - v_live;
                            kp[i].Pos[d] = (MyDouble)x_final;
                            kp[i].Vel[d] = (MyFloat)v_final;
                        }
                        if(!row_ok) {acc.loop_ok = 0; return;}
                        if(position_outside_domain_extent(kp[i].Pos[0], kp[i].Pos[1], kp[i].Pos[2],
                                                          dc0, dc1, dc2, dlen)) {
                            acc.outgrown = 1;
                        }
                        if(kp[i].Type == 0 && kc != nullptr && i < ngas) {
                            char *c_bytes = reinterpret_cast<char *>(&kc[i]);
                            if(pl.has_vel_pred) {
                                auto *vp = reinterpret_cast<Vec3<MyFloat> *>(c_bytes + pl.off_vel_pred);
                                for(int d = 0; d < 3; ++d) {(*vp)[d] += (MyFloat)dv_corr[d];}
                            }
                            const double u_old = (double)kc[i].InternalEnergy;
                            if(!isfinite(u_old)) {acc.loop_ok = 0; return;}
                            double u_new = r.u_tgt;
                            bool u_ext_floor = false;
                            if(exp_ready && (u_old != r.u_exp)) {
                                u_new = r.u_tgt + (u_old - r.u_exp);
                                if(u_new <= min_u && u_old >= min_u) {
                                    u_new = u_old;
                                    u_ext_floor = true;
                                }
                                any_ext = true;
                            }
                            const double scale_u = (u_old > 0.0) ? (u_new / u_old) : 1.0;
                            double up_new = u_new;
                            if(pl.has_u_pred) {
                                auto *up = reinterpret_cast<MyFloat *>(c_bytes + pl.off_u_pred);
                                up_new = (double)(*up) * scale_u;
                            }
                            const bool u_bad = u_ext_floor
                                ? (!isfinite(u_new) || !isfinite(up_new) || u_new < min_u || up_new < min_u)
                                : (!isfinite(u_new) || !isfinite(up_new) || u_new <= min_u || up_new <= min_u);
                            if(u_bad) {acc.loop_ok = 0; return;}
                            kc[i].InternalEnergy = (MyFloat)u_new;
                            if(pl.has_u_pred) {
                                *reinterpret_cast<MyFloat *>(c_bytes + pl.off_u_pred) = (MyFloat)up_new;
                            }
#ifdef MAGNETIC
                            double dB_corr[3] = {0.0, 0.0, 0.0};
                            for(int d = 0; d < 3; ++d) {
                                const double b_live = (double)kc[i].B[d];
                                if(!isfinite(b_live) || !isfinite(r.B_tgt[d])) {row_ok = false; break;}
                                double b_final = r.B_tgt[d];
#ifndef MHD_ALTERNATIVE_LEAPFROG_SCHEME
                                if(exp_ready && (b_live != r.B_exp[d])) {
                                    b_final = r.B_tgt[d] + (b_live - r.B_exp[d]);
                                    any_ext = true;
                                }
#endif
                                if(!isfinite(b_final)) {row_ok = false; break;}
                                dB_corr[d] = b_final - b_live;
                                kc[i].B[d] = (MyFloat)b_final;
                            }
                            if(!row_ok) {acc.loop_ok = 0; return;}
                            if(pl.has_B_pred) {
                                auto *bp = reinterpret_cast<Vec3<MyFloat> *>(c_bytes + pl.off_B_pred);
                                for(int d = 0; d < 3; ++d) {
                                    (*bp)[d] += (MyFloat)dB_corr[d];
#ifdef MHD_ALTERNATIVE_LEAPFROG_SCHEME
                                    kc[i].B[d] = (*bp)[d];
#endif
                                }
                            }
#if defined(MHD_ALTERNATIVE_LEAPFROG_SCHEME) && defined(DIVBCLEANING_DEDNER)
                            if(pl.has_phi_pred) {
                                kc[i].Phi = *reinterpret_cast<MyFloat *>(c_bytes + pl.off_phi_pred);
                            }
#endif
#endif
                        }
                        if(any_ext) {acc.ext_comp++;}
                    }
#ifdef ADAPTIVE_TREEFORCE_UPDATE
                    if(is_l0_member) {
                        const double dt_macro_phys = get_particle_timestep_in_physical(i, kp);
                        const double tau_check = (double)kp[i].time_since_last_treeforce + dt_macro_phys;
                        if(tau_check >= (double)kp[i].tdyn_step_for_treeforce * ADAPTIVE_TREEFORCE_UPDATE
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
                           || (kp[i].Type == 0 && tau_check >= (double)kp[i].Min_Sink_FeedbackTime)
#endif
                          ) {
                            kp[i].time_since_last_treeforce = 1.0e30;
                        }
                    }
#endif
#ifdef HERMITE_INTEGRATION
                    if(is_l0_member) {
                        kp[i].ml_ws_hermite_guard.guard_epoch     = l0_he;
                        kp[i].ml_ws_hermite_guard.guard_id        = kp[i].ID;
                        kp[i].ml_ws_hermite_guard.guard_child_num = kp[i].ID_child_number;
                        kp[i].ml_ws_hermite_guard.guard_gen       = kp[i].ID_generation;
                        kp[i].ml_ws_hermite_guard.guard_type      = (int32_t)kp[i].Type;
                    }
#endif
#ifdef PM_PLACEHIGHRESREGION
                    if(((1 << kp[i].Type) & (PM_PLACEHIGHRESREGION))) {
                        if(kp[i].Pos[0] <= xmin_hr0 || kp[i].Pos[0] >= xmax_hr0 ||
                           kp[i].Pos[1] <= xmin_hr1 || kp[i].Pos[1] >= xmax_hr1 ||
                           kp[i].Pos[2] <= xmin_hr2 || kp[i].Pos[2] >= xmax_hr2) {
                            acc.loop_ok = 0;
                        }
                    }
#endif
                }, ired);
            Kokkos::DefaultExecutionSpace().fence("ws_item1_gpu_done");
            loop_ok      = ired.loop_ok;
            outgrown_loc = ired.outgrown;
            ext_comp_loc = ired.ext_comp;
        } else {
            gizmo_gpu_sync_all();
            const uint8_t    *pm = g_wss.promoted_mask.data();
            const WsResidual *yr = classical_mode ? nullptr : g_wss.y_res_host.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(&:loop_ok) reduction(|:outgrown_loc) reduction(+:ext_comp_loc)
#endif
            for(int i = 0; i < NumPart; ++i) {
                const bool is_l0_member = (pm[i] == WS_OWN_ACTIVE) &&
                                          (P[i].Mass > 0.0) &&
                                          (P[i].TimeBin == macro_bin) &&
                                          (P[i].Ti_begstep == macro_t0);
                bool skip_item1 = classical_mode || !is_l0_member;
#ifdef KETJU_REGULARIZATION
                if(P[i].KetjuIntegrated != 0) {skip_item1 = true;}
#endif
                if(!skip_item1 && yr != nullptr) {
                    const WsResidual &r = yr[i];
                    bool row_ok = true;
                    bool any_ext = false;
                    double dx_ext[3] = {0.0, 0.0, 0.0};
                    if(exp_ready) {
                        const double x0_live = (double)P[i].Pos[0];
                        const double x1_live = (double)P[i].Pos[1];
                        const double x2_live = (double)P[i].Pos[2];
                        if(!std::isfinite(x0_live) || !std::isfinite(x1_live) || !std::isfinite(x2_live)) {
                            loop_ok = 0;
                            continue;
                        }
                        double ddx = x0_live - r.x_und[0];
                        double ddy = x1_live - r.x_und[1];
                        double ddz = x2_live - r.x_und[2];
                        NEAREST_XYZ(ddx, ddy, ddz, -1);
                        const double d_raw[3] = {ddx, ddy, ddz};
                        const double x_live_a[3] = {x0_live, x1_live, x2_live};
                        for(int d = 0; d < 3; ++d) {
                            const double x_scale = std::max(std::max(fabs(x_live_a[d]), fabs(r.x_und[d])), r.x_abs[d]);
                            if(fabs(d_raw[d]) > v_rel_tol * x_scale) {
                                dx_ext[d] = d_raw[d];
                                any_ext = true;
                            }
                        }
                    }
                    double dv_corr[3] = {0.0, 0.0, 0.0};
                    for(int d = 0; d < 3; ++d) {
                        const double v_live = (double)P[i].Vel[d];
                        if(!std::isfinite(v_live) || !std::isfinite(r.x_tgt[d]) || !std::isfinite(r.v_tgt[d])) {
                            row_ok = false;
                            break;
                        }
                        double dv_ext = 0.0;
                        if(exp_ready) {
                            const bool v_changed = (r.v_pm_abs[d] == 0.0)
                                ? (v_live != r.v_exp[d])
                                : (fabs(v_live - r.v_exp[d]) >
                                   v_rel_tol * std::max(std::max(fabs(v_live), fabs(r.v_exp[d])), r.v_pm_abs[d]));
                            if(v_changed) {
                                dv_ext = v_live - r.v_exp[d];
                                any_ext = true;
                            }
                        }
                        const double x_final = r.x_tgt[d] + dx_ext[d];
                        const double v_final = r.v_tgt[d] + dv_ext;
                        if(!std::isfinite(x_final) || !std::isfinite(v_final)) {row_ok = false; break;}
                        dv_corr[d] = v_final - v_live;
                        P[i].Pos[d] = (MyDouble)x_final;
                        P[i].Vel[d] = (MyFloat)v_final;
                    }
                    if(!row_ok) {loop_ok = 0; continue;}
                    if(position_outside_domain_extent(P[i].Pos[0], P[i].Pos[1], P[i].Pos[2],
                                                      dc0, dc1, dc2, dlen)) {
                        outgrown_loc = 1;
                    }
                    if(P[i].Type == 0 && CellP != nullptr && i < N_gas) {
                        char *c_bytes = reinterpret_cast<char *>(&CellP[i]);
                        if(pl.has_vel_pred) {
                            auto *vp = reinterpret_cast<Vec3<MyFloat> *>(c_bytes + pl.off_vel_pred);
                            for(int d = 0; d < 3; ++d) {(*vp)[d] += (MyFloat)dv_corr[d];}
                        }
                        const double u_old = (double)CellP[i].InternalEnergy;
                        if(!std::isfinite(u_old)) {loop_ok = 0; continue;}
                        double u_new = r.u_tgt;
                        bool u_ext_floor = false;
                        if(exp_ready && (u_old != r.u_exp)) {
                            const double du_ext = u_old - r.u_exp;
                            u_new = r.u_tgt + du_ext;
                            if(u_new <= min_u && u_old >= min_u) {
                                u_new = u_old;
                                u_ext_floor = true;
                            }
                            any_ext = true;
                        }
                        const double scale_u = (u_old > 0.0) ? (u_new / u_old) : 1.0;
                        double up_new = u_new;
                        if(pl.has_u_pred) {
                            auto *up = reinterpret_cast<MyFloat *>(c_bytes + pl.off_u_pred);
                            up_new = (double)(*up) * scale_u;
                        }
                        const bool u_bad = u_ext_floor
                            ? (!std::isfinite(u_new) || !std::isfinite(up_new) || u_new < min_u || up_new < min_u)
                            : (!std::isfinite(u_new) || !std::isfinite(up_new) || u_new <= min_u || up_new <= min_u);
                        if(u_bad) {
                            loop_ok = 0;
                            continue;
                        }
                        CellP[i].InternalEnergy = (MyFloat)u_new;
                        if(pl.has_u_pred) {
                            *reinterpret_cast<MyFloat *>(c_bytes + pl.off_u_pred) = (MyFloat)up_new;
                        }
#ifdef MAGNETIC
                        double dB_corr[3] = {0.0, 0.0, 0.0};
                        for(int d = 0; d < 3; ++d) {
                            const double b_live = (double)CellP[i].B[d];
                            if(!std::isfinite(b_live) || !std::isfinite(r.B_tgt[d])) {row_ok = false; break;}
                            double b_final = r.B_tgt[d];
#ifndef MHD_ALTERNATIVE_LEAPFROG_SCHEME
                            if(exp_ready && (b_live != r.B_exp[d])) {
                                b_final = r.B_tgt[d] + (b_live - r.B_exp[d]);
                                any_ext = true;
                            }
#endif
                            if(!std::isfinite(b_final)) {row_ok = false; break;}
                            dB_corr[d] = b_final - b_live;
                            CellP[i].B[d] = (MyFloat)b_final;
                        }
                        if(!row_ok) {loop_ok = 0; continue;}
                        if(pl.has_B_pred) {
                            auto *bp = reinterpret_cast<Vec3<MyFloat> *>(c_bytes + pl.off_B_pred);
                            for(int d = 0; d < 3; ++d) {
                                (*bp)[d] += (MyFloat)dB_corr[d];
#ifdef MHD_ALTERNATIVE_LEAPFROG_SCHEME
                                CellP[i].B[d] = (*bp)[d];
#endif
                            }
                        }
#if defined(MHD_ALTERNATIVE_LEAPFROG_SCHEME) && defined(DIVBCLEANING_DEDNER)
                        if(pl.has_phi_pred) {
                            CellP[i].Phi = *reinterpret_cast<MyFloat *>(c_bytes + pl.off_phi_pred);
                        }
#endif
#endif
                    }
                    if(any_ext) {ext_comp_loc++;}
                }
#ifdef ADAPTIVE_TREEFORCE_UPDATE
                if(is_l0_member) {
                    const double dt_macro_phys = get_particle_timestep_in_physical(i, P);
                    const double tau_check = (double)P[i].time_since_last_treeforce + dt_macro_phys;
                    if(tau_check >= (double)P[i].tdyn_step_for_treeforce * ADAPTIVE_TREEFORCE_UPDATE
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
                       || (P[i].Type == 0 && tau_check >= (double)P[i].Min_Sink_FeedbackTime)
#endif
                      ) {
                        P[i].time_since_last_treeforce = 1.0e30;
                    }
                }
#endif
#ifdef HERMITE_INTEGRATION
                if(is_l0_member) {
                    P[i].ml_ws_hermite_guard.guard_epoch     = l0_he;
                    P[i].ml_ws_hermite_guard.guard_id        = P[i].ID;
                    P[i].ml_ws_hermite_guard.guard_child_num = P[i].ID_child_number;
                    P[i].ml_ws_hermite_guard.guard_gen       = P[i].ID_generation;
                    P[i].ml_ws_hermite_guard.guard_type      = (int32_t)P[i].Type;
                }
#endif
#ifdef PM_PLACEHIGHRESREGION
                if(((1 << P[i].Type) & (PM_PLACEHIGHRESREGION))) {
                    if(P[i].Pos[0] <= xmin_hr0 || P[i].Pos[0] >= xmax_hr0 ||
                       P[i].Pos[1] <= xmin_hr1 || P[i].Pos[1] >= xmax_hr1 ||
                       P[i].Pos[2] <= xmin_hr2 || P[i].Pos[2] >= xmax_hr2) {
                        loop_ok = 0;
                    }
                }
#endif
            }
        }
        if(outgrown_loc) {DomainExtentOutgrownLocal = 1;}
        if(!loop_ok) {ok_loc = 0;}
        g_wss.n_item1_ext_comp_tot += ext_comp_loc;
    }

    int ok_all = 0;
    MPI_Allreduce(&ok_loc, &ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    g_wss.y_res_valid_n   = 0;
    g_wss.promoted_mask.clear();
    g_wss.exp_state_ready = false;
    g_wss.wall_item1_s += (MPI_Wtime() - t_start);

    if(!ok_all) {
        if(g_wss.macro_k_idx >= 0 && g_wss.macro_k_idx < WS_NK_ALL) {
            g_wss.n_macro_rej_item1[g_wss.macro_k_idx]++;
            ws_note_slot_reject(g_wss.macro_k_idx);
        }
        if(!ws_restore_rollback_ckpt(g_wss.l0_ckpt_serial)) {
            gizmo_request_controlled_stop(90001099, "ml_whole_state_step: rollback ckpt restore failed", __FILE__, __LINE__, __FUNCTION__);
        }
        return false;
    }

    /* O(1) spatial dirty mark + symmetric step cache + walk shadow invalidation (slots unchanged). */
    if(NumPart > 0) {
        gizmo_mark_kernel_radius_dirty_range(0, NumPart);
        nlr_mode_b_sym_step_cache_invalidate();
        host_walk_shadow_invalidate();
    }
    source_reach_map_drop();
    gpu_sidx_notify_owned_changed();
    gpu_particles_arena_invalidate();
    return true;
}

bool ml_whole_state_step_end(void)
{
    if(g_ml_whole_state_mode_param < 2) {return true;}

    /* Track pure-native sub-step duration per N_active decade (rank-uniform via MPI_MAX). */
    if(!g_wss.macro_active && !g_wss.l1_active && !g_wss.l1_committed_monitor_pending &&
       Flag_FullStep == 0 && g_wss.last_substep_psteps > 0.0) {
        const double dt_loc = MPI_Wtime() - g_wss.last_substep_wtime;
        double dt_max = 0.0;
        MPI_Allreduce(&dt_loc, &dt_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if(dt_max > 0.0) {
            g_wss.last_substep_dur_s = dt_max;
            const int bkt = ws_log10_n_bucket(g_wss.last_substep_n_act);
            if(!g_wss.have_substep_s_by_logN[bkt]) {
                g_wss.ema_substep_s_by_logN[bkt] = dt_max;
                g_wss.have_substep_s_by_logN[bkt] = true;
            } else {
                g_wss.ema_substep_s_by_logN[bkt] = 0.85 * g_wss.ema_substep_s_by_logN[bkt] + 0.15 * dt_max;
            }
            const double rate = dt_max / g_wss.last_substep_psteps;
            if(!g_wss.have_substep_rate) {
                g_wss.ema_substep_s_per_pstep = rate;
                g_wss.have_substep_rate = true;
            } else {
                g_wss.ema_substep_s_per_pstep = 0.85 * g_wss.ema_substep_s_per_pstep + 0.15 * rate;
            }
        }
        g_wss.last_substep_psteps = 0.0;
    }

    /* Step E: Post-force drift monitor on committed standalone Mode B endpoints.
     * Routes all sampled monitor keys globally (migration-safe), scans ONLY ActiveParticleList
     * (O(N_active)), enforces coverage, wraps allocations with collective error voting,
     * and normalizes by max(|a_nat|, a_rms_nat). */
    if(g_wss.l1_committed_monitor_pending) {
        g_wss.l1_committed_monitor_pending = false;
        struct WsMonEntry {
            WsIdentKey key;
            double     a_roll[3];
        };
        std::vector<WsMonEntry> loc_mon;
        std::vector<int> rcnt_m, rdisp_m;
        int mon_alloc_loc = 1;
        try {
            const size_t n_m = std::min(g_wss.l1_monitor_keys.size(), g_wss.l1_monitor_a_roll.size());
            loc_mon.reserve(n_m);
            for(size_t m = 0; m < n_m; ++m) {
                WsMonEntry e{};
                e.key = g_wss.l1_monitor_keys[m];
                for(int d = 0; d < 3; ++d) {e.a_roll[d] = g_wss.l1_monitor_a_roll[m][d];}
                loc_mon.push_back(e);
            }
            rcnt_m.assign((size_t)NTask, 0);
            rdisp_m.assign((size_t)NTask, 0);
        } catch(...) {
            mon_alloc_loc = 0;
        }
        int mon_alloc_all = 0;
        MPI_Allreduce(&mon_alloc_loc, &mon_alloc_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!mon_alloc_all) {
            g_wss.l1_force_shadow_audit_next = true;
        } else {
            const int nb_m = (int)(loc_mon.size() * sizeof(WsMonEntry));
            MPI_Allgather(&nb_m, 1, MPI_INT, rcnt_m.data(), 1, MPI_INT, MPI_COMM_WORLD);
            int tot_bm = 0;
            for(int r = 0; r < NTask; ++r) {rdisp_m[(size_t)r] = tot_bm; tot_bm += rcnt_m[(size_t)r];}
            const size_t n_all_m = (size_t)tot_bm / sizeof(WsMonEntry);
            if(n_all_m > 0) {
                std::vector<WsMonEntry> all_mon;
                std::vector<double> loc_da2, loc_an2, loc_ar2;
                int mon_buf_loc = 1;
                try {
                    all_mon.resize(n_all_m);
                    loc_da2.reserve(n_all_m);
                    loc_an2.reserve(n_all_m);
                    loc_ar2.reserve(n_all_m);
                } catch(...) {
                    mon_buf_loc = 0;
                }
                int mon_buf_all = 0;
                MPI_Allreduce(&mon_buf_loc, &mon_buf_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                if(!mon_buf_all) {
                    g_wss.l1_force_shadow_audit_next = true;
                } else {
                    MPI_Allgatherv(loc_mon.empty() ? nullptr : loc_mon.data(), nb_m, MPI_BYTE,
                                   all_mon.data(), rcnt_m.data(), rdisp_m.data(), MPI_BYTE, MPI_COMM_WORLD);
                    std::sort(all_mon.begin(), all_mon.end(), [](const WsMonEntry &a, const WsMonEntry &b) {
                        return ws_ident_less(a.key, b.key);
                    });
                    const int n_act_m = (int)ActiveParticleList.size();
                    for(int a = 0; a < n_act_m; ++a) {
                        const int i = ActiveParticleList[(size_t)a];
                        if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
                        const WsIdentKey pk{(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number,
                                            (uint64_t)P[i].ID_generation, (int32_t)P[i].Type, 0};
                        WsMonEntry q{}; q.key = pk;
                        auto it = std::lower_bound(all_mon.begin(), all_mon.end(), q,
                            [](const WsMonEntry &x, const WsMonEntry &y) {return ws_ident_less(x.key, y.key);});
                        if(it == all_mon.end() || !ws_ident_eq(it->key, pk)) {continue;}
                        const double da0 = (double)P[i].GravAccel[0] - it->a_roll[0];
                        const double da1 = (double)P[i].GravAccel[1] - it->a_roll[1];
                        const double da2 = (double)P[i].GravAccel[2] - it->a_roll[2];
                        const double an0 = (double)P[i].GravAccel[0];
                        const double an1 = (double)P[i].GravAccel[1];
                        const double an2 = (double)P[i].GravAccel[2];
                        const double ar0 = it->a_roll[0], ar1 = it->a_roll[1], ar2 = it->a_roll[2];
                        loc_da2.push_back(da0*da0 + da1*da1 + da2*da2);
                        loc_an2.push_back(an0*an0 + an1*an1 + an2*an2);
                        loc_ar2.push_back(ar0*ar0 + ar1*ar1 + ar2*ar2);
                    }
                    double sum_loc[3] = {0.0, 0.0, (double)loc_da2.size()}, sum_glob[3]{};
                    for(size_t k = 0; k < loc_da2.size(); ++k) {
                        sum_loc[0] += loc_an2[k];
                        sum_loc[1] += loc_ar2[k];
                    }
                    MPI_Allreduce(sum_loc, sum_glob, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                    const long long n_matched_m = (long long)llround(sum_glob[2]);
                    const bool cov_ok = (n_matched_m >= std::max<long long>(1LL, (long long)n_all_m / 2LL));
                    double rel_a = 0.0;
                    if(!cov_ok) {
                        rel_a = 1.0;
                    } else {
                        const double a_rms2 = sum_glob[0] / (double)n_matched_m;
                        if(a_rms2 <= 0.0) {
                            rel_a = (sum_glob[1] > 0.0) ? 1.0 : 0.0;
                        } else {
                            double norm_err_loc = 0.0;
                            for(size_t k = 0; k < loc_da2.size(); ++k) {
                                norm_err_loc += loc_da2[k] / DMAX(loc_an2[k], a_rms2);
                            }
                            double norm_err_glob = 0.0;
                            MPI_Allreduce(&norm_err_loc, &norm_err_glob, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                            rel_a = sqrt(norm_err_glob / (double)n_matched_m);
                        }
                    }
                    if(rel_a > 0.25) {
                        g_wss.l1_force_shadow_audit_next = true;
                        if(g_wss.l1_monitor_s_idx >= 0 && g_wss.l1_monitor_s_idx < WS_NL1) {
                            ws_note_l1_slot_reject(g_wss.l1_monitor_s_idx);
                        }
                    }
                }
            }
        }
        g_wss.l1_monitor_keys.clear();
        g_wss.l1_monitor_a_roll.clear();
    }

    /* Step B: Resolve pending zero-rollback shadow audit on native endpoint t1.
     * Globally routes <= 256 samples (migration-safe), scans ONLY ActiveParticleList,
     * wraps all allocations with collective error voting, forward-closes predicted state via
     * ws_eval_macro_close (phase-identical to post-closing native), and checks all physical
     * accuracy and conservation gates: dx_p95 < 1e-2, dx_max < 5e-2, dv_rms < 1e-2,
     * gas du_rms < 1e-2, momentum < 5e-3, |E_roll - E_nat| / E_kin_nat < 5e-3 (incl. thermal,
     * magnetic, and potential energy), and full-cohort MFV mass ledger <= 1e-10. */
    if(!g_wss.macro_active && g_wss.l1_shadow_active && All.Ti_Current >= g_wss.l1_shadow_t1) {
        const int as = g_wss.l1_shadow_s_idx;
        const bool exact_t1 = (All.Ti_Current == g_wss.l1_shadow_t1);
        if(exact_t1) {
            std::vector<int> rcnt_s, rdisp_s, dr_cnt, dr_disp;
            int sh_alloc_loc = 1;
            try {
                rcnt_s.assign((size_t)NTask, 0);
                rdisp_s.assign((size_t)NTask, 0);
                dr_cnt.assign((size_t)NTask, 0);
                dr_disp.assign((size_t)NTask, 0);
            } catch(...) {
                sh_alloc_loc = 0;
            }
            int sh_alloc_all = 0;
            MPI_Allreduce(&sh_alloc_loc, &sh_alloc_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(!sh_alloc_all) {
                if(as >= 0 && as < WS_NL1) {g_wss.l1_audit_drop[as]++;}
            } else {
                const int nb_s = (int)(g_wss.l1_shadow_samples.size() * sizeof(WsAuditSample));
                MPI_Allgather(&nb_s, 1, MPI_INT, rcnt_s.data(), 1, MPI_INT, MPI_COMM_WORLD);
                int tot_bs = 0;
                for(int r = 0; r < NTask; ++r) {rdisp_s[(size_t)r] = tot_bs; tot_bs += rcnt_s[(size_t)r];}
                const size_t n_all_s = (size_t)tot_bs / sizeof(WsAuditSample);
                std::vector<WsAuditSample> all_samp;
                std::vector<double> dr_loc;
                int sh_buf_loc = 1;
                try {
                    all_samp.resize(n_all_s);
                    dr_loc.reserve(n_all_s);
                } catch(...) {
                    sh_buf_loc = 0;
                }
                int sh_buf_all = 0;
                MPI_Allreduce(&sh_buf_loc, &sh_buf_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                if(!sh_buf_all) {
                    if(as >= 0 && as < WS_NL1) {g_wss.l1_audit_drop[as]++;}
                } else {
                    if(n_all_s > 0) {
                        MPI_Allgatherv(g_wss.l1_shadow_samples.empty() ? nullptr : g_wss.l1_shadow_samples.data(),
                                       nb_s, MPI_BYTE, all_samp.data(), rcnt_s.data(), rdisp_s.data(),
                                       MPI_BYTE, MPI_COMM_WORLD);
                        std::sort(all_samp.begin(), all_samp.end(), [](const WsAuditSample &a, const WsAuditSample &b) {
                            return ws_ident_less(a.key, b.key);
                        });
                    }

                    long long matched_loc = 0, gas_matched_loc = 0, symp_fail_loc = 0;
                    double dx_max_loc = 0.0, dv_sq_loc = 0.0, vs_sq_loc = 0.0, du_sq_loc = 0.0;
                    double dp_loc[3] = {0.0, 0.0, 0.0}, p_abs_loc = 0.0;
                    double dL_loc[3] = {0.0, 0.0, 0.0}, L_nat_loc[3] = {0.0, 0.0, 0.0}, rL_abs_loc = 0.0;
                    double e_roll_loc = 0.0, e_nat_loc = 0.0, e_kin_nat_loc = 0.0;
                    const double x_ref_sh[3] = {
                        g_wss.l1_pot_frame_active.valid ? g_wss.l1_pot_frame_active.x0[0] : 0.0,
                        g_wss.l1_pot_frame_active.valid ? g_wss.l1_pot_frame_active.x0[1] : 0.0,
                        g_wss.l1_pot_frame_active.valid ? g_wss.l1_pot_frame_active.x0[2] : 0.0
                    };
                    const double inv_a_sh = (All.cf_atime > 0.0) ? (1.0 / All.cf_atime) : 1.0;
                    const double a3inv_sh = (All.cf_a3inv > 0.0) ? All.cf_a3inv : 1.0;
                    const int n_act_sh = (int)ActiveParticleList.size();
                    const gas_cell_data c_zero_sh{};
                    if(n_all_s > 0 && n_act_sh > 0) {
                        for(int a = 0; a < n_act_sh; ++a) {
                            const int i = ActiveParticleList[(size_t)a];
                            if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0) || P[i].Ti_current != All.Ti_Current) {continue;}
                            const WsIdentKey pk{(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number,
                                                (uint64_t)P[i].ID_generation, (int32_t)P[i].Type, 0};
                            WsAuditSample q{}; q.key = pk;
                            auto it = std::lower_bound(all_samp.begin(), all_samp.end(), q,
                                [](const WsAuditSample &x, const WsAuditSample &y) {return ws_ident_less(x.key, y.key);});
                            if(it == all_samp.end() || !ws_ident_eq(it->key, pk)) {continue;}
                            const WsAuditSample &sm = *it;
                            const bool has_cell = (sm.has_cell != 0 && P[i].Type == 0 && CellP != nullptr && i < N_gas);
                            particle_data p_pred = P[i];
                            gas_cell_data c_pred = has_cell ? CellP[i] : c_zero_sh;
                            for(int d = 0; d < 3; ++d) {
                                p_pred.Pos[d] = (MyDouble)sm.pos[d];
                                p_pred.Vel[d] = (MyFloat)sm.vel[d];
                            }
                            if(has_cell) {
                                c_pred.InternalEnergy = (MyFloat)sm.u_int;
#ifdef MAGNETIC
                                for(int d = 0; d < 3; ++d) {
                                    c_pred.B[d]     = (MyFloat)sm.B_vec[d];
                                    c_pred.BPred[d] = (MyFloat)sm.B_vec[d];
                                }
#endif
                            }
                            if(!has_cell && sm.dtk_excess != 0.0 && std::isfinite(sm.dtk_excess)) {
                                /* Apply pre-closing-kick correction BEFORE ws_eval_macro_close so
                                 * special boundary conditions act on the final corrected velocity,
                                 * using the shared ws_eval_symp_close_dv() helper (shadow convention:
                                 * native GravAccel at native position). */
                                double dv_sh[3];
                                if(!ws_eval_symp_close_dv(P[i], sm.a_roll, sm.dtk_excess, sm.dti_sub,
                                                          g_wss.l1_shadow_t0, g_wss.l1_shadow_t1, dv_sh)) {
                                    symp_fail_loc++;
                                    continue;
                                }
                                for(int d = 0; d < 3; ++d) {p_pred.Vel[d] += (MyFloat)dv_sh[d];}
                            }
                            particle_data p_closed{};
                            gas_cell_data c_closed{};
                            if(!ws_eval_macro_close(p_pred, c_pred, has_cell, P[i], has_cell ? CellP[i] : c_zero_sh,
                                                    g_wss.l1_shadow_t0, g_wss.l1_shadow_t1, g_wss.l1_shadow_ti_pm_close,
                                                    p_closed, c_closed)) {
                                continue;
                            }
                            matched_loc++;
                            double d0 = (double)P[i].Pos[0] - sm.pos[0];
                            double d1 = (double)P[i].Pos[1] - sm.pos[1];
                            double d2 = (double)P[i].Pos[2] - sm.pos[2];
                            NEAREST_XYZ(d0, d1, d2, -1);
                            const double dr = sqrt(d0*d0 + d1*d1 + d2*d2) / sm.h_scale;
                            dr_loc.push_back(dr);
                            if(dr > dx_max_loc) {dx_max_loc = dr;}
                            double v_nat2 = 0.0;
                            for(int d = 0; d < 3; ++d) {
                                const double vn = (double)P[i].Vel[d];
                                const double vr = (double)p_closed.Vel[d];
                                const double dv = vn - vr;
                                dv_sq_loc += dv * dv;
                                v_nat2    += vn * vn;
                                dp_loc[d] += (double)P[i].Mass * (vr - vn);
                            }
                            vs_sq_loc += sm.v_scale * sm.v_scale;
                            const double mi_nat = (double)P[i].Mass;
                            p_abs_loc += mi_nat * sqrt(v_nat2);
                            double rxn = (double)P[i].Pos[0] - x_ref_sh[0];
                            double ryn = (double)P[i].Pos[1] - x_ref_sh[1];
                            double rzn = (double)P[i].Pos[2] - x_ref_sh[2];
                            NEAREST_XYZ(rxn, ryn, rzn, -1);
                            double rxr = (double)p_closed.Pos[0] - x_ref_sh[0];
                            double ryr = (double)p_closed.Pos[1] - x_ref_sh[1];
                            double rzr = (double)p_closed.Pos[2] - x_ref_sh[2];
                            NEAREST_XYZ(rxr, ryr, rzr, -1);
                            const double ln0 = mi_nat * (ryn * (double)P[i].Vel[2] - rzn * (double)P[i].Vel[1]);
                            const double ln1 = mi_nat * (rzn * (double)P[i].Vel[0] - rxn * (double)P[i].Vel[2]);
                            const double ln2 = mi_nat * (rxn * (double)P[i].Vel[1] - ryn * (double)P[i].Vel[0]);
                            const double lr0 = mi_nat * (ryr * (double)p_closed.Vel[2] - rzr * (double)p_closed.Vel[1]);
                            const double lr1 = mi_nat * (rzr * (double)p_closed.Vel[0] - rxr * (double)p_closed.Vel[2]);
                            const double lr2 = mi_nat * (rxr * (double)p_closed.Vel[1] - ryr * (double)p_closed.Vel[0]);
                            L_nat_loc[0] += ln0; L_nat_loc[1] += ln1; L_nat_loc[2] += ln2;
                            dL_loc[0]    += (lr0 - ln0); dL_loc[1] += (lr1 - ln1); dL_loc[2] += (lr2 - ln2);
                            rL_abs_loc   += mi_nat * sqrt(rxn*rxn + ryn*ryn + rzn*rzn) * sqrt(v_nat2);

                            const double phi_delta_code =
                                -((double)P[i].GravAccel[0] * (-d0) +
                                  (double)P[i].GravAccel[1] * (-d1) +
                                  (double)P[i].GravAccel[2] * (-d2));
                            double ekin_n = 0.0, ekin_r = 0.0;
                            e_nat_loc     += ws_row_physical_energy(P[i], has_cell ? &CellP[i] : nullptr,
                                                                    inv_a_sh, a3inv_sh, 0.0, ekin_n);
                            e_roll_loc    += ws_row_physical_energy(p_closed, has_cell ? &c_closed : nullptr,
                                                                    inv_a_sh, a3inv_sh, phi_delta_code, ekin_r);
                            e_kin_nat_loc += ekin_n;
                            if(has_cell) {
                                gas_matched_loc++;
                                const double un = (double)CellP[i].InternalEnergy;
                                const double ur = (double)c_closed.InternalEnergy;
                                const double du_rel = (ur - un) / DMAX(fabs(un), DMAX((double)All.MinEgySpec, 1.0e-30));
                                du_sq_loc += du_rel * du_rel;
                            }
                        }
                    }

                    const int n_dr_loc = (int)dr_loc.size();
                    MPI_Allgather(&n_dr_loc, 1, MPI_INT, dr_cnt.data(), 1, MPI_INT, MPI_COMM_WORLD);
                    int tot_dr = 0;
                    for(int r = 0; r < NTask; ++r) {dr_disp[(size_t)r] = tot_dr; tot_dr += dr_cnt[(size_t)r];}
                    std::vector<double> dr_all;
                    int dr_buf_loc = 1;
                    try {
                        dr_all.resize((size_t)tot_dr);
                    } catch(...) {
                        dr_buf_loc = 0;
                    }
                    int dr_buf_all = 0;
                    MPI_Allreduce(&dr_buf_loc, &dr_buf_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                    if(!dr_buf_all) {
                        if(as >= 0 && as < WS_NL1) {g_wss.l1_audit_drop[as]++;}
                    } else {
                        if(tot_dr > 0) {
                            MPI_Allgatherv(dr_loc.empty() ? nullptr : dr_loc.data(), n_dr_loc, MPI_DOUBLE,
                                           dr_all.data(), dr_cnt.data(), dr_disp.data(), MPI_DOUBLE, MPI_COMM_WORLD);
                            std::sort(dr_all.begin(), dr_all.end());
                        }
                        const double dx_p95_glob = (tot_dr > 0)
                            ? dr_all[(size_t)std::min(tot_dr - 1, (int)floor(0.95 * (double)(tot_dr - 1)))] : 1.0;

                        long long mt_loc[3] = {matched_loc, gas_matched_loc, symp_fail_loc}, mt_glob[3]{};
                        MPI_Allreduce(mt_loc, mt_glob, 3, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
                        double agg_loc[17] = {dv_sq_loc, vs_sq_loc, du_sq_loc,
                                              dp_loc[0], dp_loc[1], dp_loc[2], p_abs_loc,
                                              e_roll_loc, e_nat_loc, e_kin_nat_loc,
                                              dL_loc[0], dL_loc[1], dL_loc[2],
                                              L_nat_loc[0], L_nat_loc[1], L_nat_loc[2], rL_abs_loc};
                        double agg_glob[17]{};
                        MPI_Allreduce(agg_loc, agg_glob, 17, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                        double dx_max_glob = 0.0;
                        MPI_Allreduce(&dx_max_loc, &dx_max_glob, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

                        const double dv_rms = (agg_glob[1] > 0.0) ? sqrt(agg_glob[0] / agg_glob[1]) : 0.0;
                        const double du_rms = (mt_glob[1] > 0) ? sqrt(agg_glob[2] / (double)mt_glob[1]) : 0.0;
                        const double ledger_rel = g_wss.l1_shadow_coh_ledger_rel;
                        const double dp_norm = sqrt(agg_glob[3]*agg_glob[3] + agg_glob[4]*agg_glob[4] + agg_glob[5]*agg_glob[5]);
                        const double p_rel   = (agg_glob[6] > 0.0) ? (dp_norm / agg_glob[6]) : (dp_norm > 0.0 ? 1.0 : 0.0);
                        const double dL_norm = sqrt(agg_glob[10]*agg_glob[10] + agg_glob[11]*agg_glob[11] + agg_glob[12]*agg_glob[12]);
                        const double L_norm  = sqrt(agg_glob[13]*agg_glob[13] + agg_glob[14]*agg_glob[14] + agg_glob[15]*agg_glob[15]);
                        const double L_denom = DMAX(L_norm, 0.1 * agg_glob[16]);
                        const double dL_rel  = (L_denom > 0.0) ? (dL_norm / L_denom) : (dL_norm > 0.0 ? 1.0 : 0.0);
                        const double de_signed = agg_glob[7] - agg_glob[8];
                        const double de_abs    = fabs(de_signed);
                        const double e_rel     = (agg_glob[9] > 0.0)
                            ? (de_abs / agg_glob[9]) : (de_abs > 0.0 ? 1.0 : 0.0);
                        const double e_rel_signed = (agg_glob[9] > 0.0)
                            ? (de_signed / agg_glob[9]) : ((de_signed > 0.0) ? 1.0 : ((de_signed < 0.0) ? -1.0 : 0.0));
                        const double drop_frac = (n_all_s > 0)
                            ? (1.0 - (double)mt_glob[0] / (double)n_all_s) : 1.0;

                        /* Cumulative signed energy-drift & systematic-bias detector across commits
                         * (prevents sub-threshold one-sided secular bias from accumulating undetected). */
                        bool secular_bias_fail = false;
                        double cum_e_report = 0.0;
                        if(as >= 0 && as < WS_NL1 && mt_glob[0] > 0) {
                            for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
                                const int l1o = ws_l1_op_sub(g_wss.l1_shadow_regime, cls);
                                if(g_wss.l1_shadow_gen[cls] > 0ULL && g_wss.l1_audit_gen[l1o][as] == g_wss.l1_shadow_gen[cls]) {
                                    const long long n_int = std::max(1LL, g_wss.l1_commits_since_audit[l1o][as]);
                                    g_wss.l1_audit_signed_n[l1o][as]++;
                                    g_wss.l1_audit_signed_sum[l1o][as]  += e_rel_signed;
                                    g_wss.l1_audit_signed_sum2[l1o][as] += e_rel_signed * e_rel_signed;
                                    g_wss.l1_audit_cum_e_drift[l1o][as] += e_rel_signed * (double)n_int;
                                    const long long na = g_wss.l1_audit_signed_n[l1o][as];
                                    const double mean_e = g_wss.l1_audit_signed_sum[l1o][as] / (double)na;
                                    const double var_e  = std::max(0.0, g_wss.l1_audit_signed_sum2[l1o][as] / (double)na - mean_e * mean_e);
                                    const double se_e   = sqrt(var_e / (double)na);
                                    const double ce     = g_wss.l1_audit_cum_e_drift[l1o][as];
                                    if(fabs(ce) > fabs(cum_e_report)) {cum_e_report = ce;}
                                    if(fabs(ce) > 1.5e-2 ||
                                       (na >= 6 && fabs(mean_e) > 5.0e-4 && fabs(mean_e) > 3.0 * se_e)) {
                                        secular_bias_fail = true;
                                    }
                                }
                            }
                        }
                        const double e_lim = (mt_glob[1] == 0) ? 2.0e-3 : 5.0e-3;
                        const bool aud_ok = (mt_glob[0] > 0) && (mt_glob[2] == 0) && !secular_bias_fail &&
                                            (dx_p95_glob < 1.0e-2) && (dx_max_glob < 5.0e-2) &&
                                            (dv_rms < 1.0e-2) && (du_rms < 1.0e-2) &&
                                            (p_rel < 2.0e-3) && (dL_rel < 2.0e-3) &&
                                            (e_rel < e_lim) && (ledger_rel <= 1.0e-10);
                        if(as >= 0 && as < WS_NL1) {
                            if(aud_ok) {
                                g_wss.l1_audit_pass[as]++;
                                for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
                                    const int l1o = ws_l1_op_sub(g_wss.l1_shadow_regime, cls);
                                    if(g_wss.l1_shadow_gen[cls] > 0ULL && g_wss.l1_audit_gen[l1o][as] == g_wss.l1_shadow_gen[cls]) {
                                        g_wss.l1_commits_since_audit[l1o][as] = 0;
                                        g_wss.l1_missed_audit_cnt[l1o][as]    = 0;
                                        g_wss.l1_audit_due[l1o][as]           = false;
                                        g_wss.l1_audit_suspended[l1o][as]     = false;
                                    }
                                }
                            } else {
                                g_wss.l1_audit_fail[as]++;
                                g_wss.l1_pot_retrain_needed = true;
                                /* Prefer a cohort sized to the potential operator's 4096-row target
                                 * (clamped to TotNumPart/4 for small boxes) before overwriting a full frame. */
                                const long long pot_retrain_floor =
                                    std::min<long long>(WS_L1_POT_N_TARGET, std::max<long long>(64LL, (long long)(All.TotNumPart / 4)));
                                g_wss.l1_pot_retrain_min_n  = std::max(g_wss.l1_pot_retrain_min_n, pot_retrain_floor);
                                ws_l1_bind_pot_context(as, 0ULL, true);
                                for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
                                    if(g_wss.l1_shadow_gen[cls] > 0ULL) {
                                        const int l1o = ws_l1_op_sub(g_wss.l1_shadow_regime, cls);
                                        g_wss.l1_audit_retired_gen[l1o][as] = g_wss.l1_shadow_gen[cls];
                                        g_wss.l1_audit_due[l1o][as]         = false;
                                        g_wss.l1_audit_suspended[l1o][as]   = false;
                                    }
                                }
                            }
                        }
                        if(ThisTask == 0) {
                            printf("[ML_WS_STEP] l1_shadow_audit: S=%d t1=%lld dx_p95=%.3e dx_max=%.3e dv_rms=%.3e du_rms=%.3e p_rel=%.3e dL_rel=%.3e e_rel=%+.3e cum_e=%+.3e m_rel=%.3e matched=%lld/%zu drop_frac=%.3f verdict=%s\n",
                                   (as >= 0 && as < WS_NL1) ? WS_L1_S_LIST[as] : 0,
                                   (long long)g_wss.l1_shadow_t1, dx_p95_glob, dx_max_glob, dv_rms, du_rms,
                                   p_rel, dL_rel, e_rel_signed, cum_e_report, ledger_rel, mt_glob[0], n_all_s, drop_frac,
                                   aud_ok ? "PASS" : (secular_bias_fail ? "FAIL_SECULAR_RETIRE" : "FAIL_RETIRE"));
                            fflush(stdout);
                        }
                    }
                }
            }
        } else if(as >= 0 && as < WS_NL1) {
            g_wss.l1_audit_drop[as]++;
        }
        g_wss.l1_shadow_active = false;
        g_wss.l1_shadow_samples.clear();
    }

    /* Collectively reduce any rank-local post-force slot mutations (SF/sink/grain conversion)
     * BEFORE retirement or commit so every rank rolls back together cleanly. */
    ws_sync_local_mut_aborts_collective();
    if((g_wss.l1_active && g_wss.l1_abort_pending) || (g_wss.macro_active && g_wss.macro_abort_pending)) {
        if(g_wss.l1_active && g_wss.l1_abort_pending && g_wss.l1_s_idx >= 0 && g_wss.l1_s_idx < WS_NL1) {
            g_wss.l1_rej_post[g_wss.l1_s_idx]++;
            ws_note_l1_slot_reject(g_wss.l1_s_idx);
        }
        if(g_wss.macro_active && g_wss.macro_abort_pending && g_wss.macro_k_idx >= 0 && g_wss.macro_k_idx < WS_NK_ALL) {
            g_wss.n_macro_rej_post[g_wss.macro_k_idx]++;
            ws_note_slot_reject(g_wss.macro_k_idx);
        }
        if(!ws_restore_rollback_ckpt(g_wss.macro_active ? g_wss.l0_ckpt_serial : g_wss.l1_ckpt_serial)) {
            gizmo_request_controlled_stop(90001099, "ml_whole_state_step: rollback ckpt restore failed", __FILE__, __LINE__, __FUNCTION__);
        }
        return false;
    }

    /* 1. Handle active Level-1 (Sub-Hierarchy) window first (both Mode A nested and Mode B standalone). */
    if(g_wss.l1_active) {
        const int s = g_wss.l1_s_idx;
        if(All.Ti_Current < g_wss.l1_t1) {
            if(!ws_retire_woken_l1_interior()) {
                if(s >= 0 && s < WS_NL1) {
                    g_wss.l1_rej_post[s]++;
                    ws_note_l1_slot_reject(s);
                }
                if(!ws_restore_rollback_ckpt(g_wss.l1_ckpt_serial)) {
            gizmo_request_controlled_stop(90001099, "ml_whole_state_step: rollback ckpt restore failed", __FILE__, __LINE__, __FUNCTION__);
        }
                return false;
            }
            if(g_wss.macro_active && !ws_retire_woken_l0_interior()) {
                if(g_wss.macro_k_idx >= 0 && g_wss.macro_k_idx < WS_NK_ALL) {
                    g_wss.n_macro_rej_post[g_wss.macro_k_idx]++;
                    ws_note_slot_reject(g_wss.macro_k_idx);
                }
                if(!ws_restore_rollback_ckpt(g_wss.l0_ckpt_serial)) {
            gizmo_request_controlled_stop(90001099, "ml_whole_state_step: rollback ckpt restore failed", __FILE__, __LINE__, __FUNCTION__);
        }
                return false;
            }
            g_wss.l1_substeps_seen++;
            return true;
        }
        if(All.Ti_Current > g_wss.l1_t1) {
            if(s >= 0 && s < WS_NL1) {
                g_wss.l1_rej_post[s]++;
                ws_note_l1_slot_reject(s);
            }
            if(!ws_restore_rollback_ckpt(g_wss.l1_ckpt_serial)) {
            gizmo_request_controlled_stop(90001099, "ml_whole_state_step: rollback ckpt restore failed", __FILE__, __LINE__, __FUNCTION__);
        }
            return false;
        }

        /* All.Ti_Current == g_wss.l1_t1 */
        if(!g_wss.l1_is_standalone) {
            /* Mode A (Nested inside L0): post-force sanity check on active L1 participants, record
             * bounded provenance into enclosing L0, advance generation-bound 16/32 audit counters,
             * and release ONLY the L1 context (preserving L0 context, rollback ckpt, and l0_hermite_epoch). */
            int sane_loc = 1;
            if(ws_check_topo_collective(g_wss.l1_topo_decomps_t0, g_wss.l1_topo_rearranges_t0)) {
                const size_t n_l1 = g_wss.l1_active_idx.size();
                for(size_t a = 0; a < n_l1; ++a) {
                    if(g_wss.l1_own_state[a] != WS_OWN_ACTIVE) {continue;}
                    const int i = g_wss.l1_active_idx[a];
                    if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
                    for(int d = 0; d < 3; ++d) {
                        if(!std::isfinite((double)P[i].Pos[d]) || !std::isfinite((double)P[i].Vel[d])) {sane_loc = 0; break;}
                    }
                    if(!sane_loc) {break;}
                    if(P[i].Type == 0 && CellP != nullptr && i < N_gas) {
                        const double u = (double)CellP[i].InternalEnergy;
                        if(!std::isfinite(u) || u < All.MinEgySpec) {sane_loc = 0; break;}
                    }
                }
            } else {
                /* Endpoint domain_Decomposition ran after Item-1: check post-migration ActiveParticleList cleanly. */
                for(size_t a = 0; a < ActiveParticleList.size(); ++a) {
                    const int i = ActiveParticleList[a];
                    if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
                    for(int d = 0; d < 3; ++d) {
                        if(!std::isfinite((double)P[i].Pos[d]) || !std::isfinite((double)P[i].Vel[d])) {sane_loc = 0; break;}
                    }
                    if(!sane_loc) {break;}
                    if(P[i].Type == 0 && CellP != nullptr && i < N_gas) {
                        const double u = (double)CellP[i].InternalEnergy;
                        if(!std::isfinite(u) || u < All.MinEgySpec) {sane_loc = 0; break;}
                    }
                }
            }
            int sane_all = 0;
            MPI_Allreduce(&sane_loc, &sane_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(!sane_all) {
                if(s >= 0 && s < WS_NL1) {
                    g_wss.l1_rej_post[s]++;
                    ws_note_l1_slot_reject(s);
                }
                if(!ws_restore_rollback_ckpt(g_wss.l1_ckpt_serial)) {
            gizmo_request_controlled_stop(90001099, "ml_whole_state_step: rollback ckpt restore failed", __FILE__, __LINE__, __FUNCTION__);
        }
                return false;
            }
            /* Merge pre-migration staged identity provenance into enclosing L0 (100% migration-safe!). */
            ws_l1_merge_provenance(g_wss.l0_nested_prov, g_wss.l1_endpoint_prov);
            if(s >= 0 && s < WS_NL1) {
                g_wss.l1_commits_nested[s]++;
                g_wss.l1_consec_rejects[s] = 0;
                g_wss.l1_backoff_until_substep[s] = 0;
                g_wss.l1_modea_reject_cost_ema[s] *= 0.90;
                for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
                    if(g_wss.l1_active_gen[cls] > 0ULL) {
                        const int l1o = ws_l1_op_sub(g_wss.l1_active_regime, cls);
                        ws_l1_sync_gen_counters_sub(l1o, s, g_wss.l1_active_gen[cls]);
                        g_wss.l1_commits_since_audit[l1o][s]++;
                        if(g_wss.l1_commits_since_audit[l1o][s] >= 16LL) {g_wss.l1_audit_due[l1o][s] = true;}
                        if(g_wss.l1_commits_since_audit[l1o][s] >= 32LL) {g_wss.l1_audit_suspended[l1o][s] = true;}
                    }
                }
            }
            ws_l1_release_context_only();
            g_wss.l1_substeps_seen++;
            /* If L1 ended strictly inside L0 (l1_t1 < macro_t1), stay in L0 and return;
             * if l1_t1 == macro_t1, fall through to resolve enclosing L0 on this exact step! */
            if(!g_wss.macro_active || All.Ti_Current < g_wss.macro_t1) {return true;}
        } else {
            /* Mode B (Standalone L1 outside L0): full global conservation + canonical momentum
             * projection + exact deployed-vs-native audit schedule. */
            double m_end = 0.0, p_end[3] = {0.0, 0.0, 0.0}, p_abs_end = 0.0, e_end = 0.0, e_abs_end = 0.0;
            ws_compute_global_invariants(m_end, p_end, p_abs_end, e_end, e_abs_end);
            const double dm_rel = fabs(m_end - g_wss.l1_m_tot_t0) / DMAX(g_wss.l1_m_tot_t0, 1.0e-30);
            double dp_norm = 0.0;
            for(int d = 0; d < 3; ++d) {
                const double dd = p_end[d] - g_wss.l1_p_can_t0[d];
                dp_norm += dd * dd;
            }
            const double dp_pre_rel = sqrt(dp_norm) / DMAX(g_wss.l1_p_abs_t0, 1.0e-30);
            const double de_rel     = fabs(e_end - g_wss.l1_e_tot_t0) / DMAX(g_wss.l1_e_abs_t0, 1.0e-30);
            const double e_lim      = All.ComovingIntegrationOn ? 0.05 : 0.005;
            bool cons_ok = (dm_rel <= 1.0e-10) && (dp_pre_rel <= 1.0e-3) && (de_rel <= e_lim);
#if defined(BOX_PERIODIC) && !defined(GRAVITY_ANALYTIC)
            if(cons_ok && m_end > 0.0) {
                const double dv0 = (g_wss.l1_p_can_t0[0] - p_end[0]) / m_end;
                const double dv1 = (g_wss.l1_p_can_t0[1] - p_end[1]) / m_end;
                const double dv2 = (g_wss.l1_p_can_t0[2] - p_end[2]) / m_end;
                if(ws_can_run_gpu_inplace(NumPart)) {
                    particle_data *kp = P;
                    gas_cell_data *kc = CellP;
                    const int ngas = N_gas;
                    Kokkos::parallel_for("ws_l1_mom_proj_gpu", Kokkos::RangePolicy<int>(0, NumPart),
                        KOKKOS_LAMBDA(const int i) {
                            if(kp[i].Mass <= 0.0) {return;}
                            kp[i].Vel[0] += (MyFloat)dv0;
                            kp[i].Vel[1] += (MyFloat)dv1;
                            kp[i].Vel[2] += (MyFloat)dv2;
                            if(kp[i].Type == 0 && kc != nullptr && i < ngas) {
                                kc[i].VelPred[0] += (MyFloat)dv0;
                                kc[i].VelPred[1] += (MyFloat)dv1;
                                kc[i].VelPred[2] += (MyFloat)dv2;
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) && (HYDRO_FIX_MESH_MOTION >= 5)
                                kc[i].ParticleVel[0] += (MyFloat)dv0;
                                kc[i].ParticleVel[1] += (MyFloat)dv1;
                                kc[i].ParticleVel[2] += (MyFloat)dv2;
#endif
                            }
                        });
                    Kokkos::DefaultExecutionSpace().fence("ws_l1_mom_proj_done");
                } else {
                    gizmo_gpu_sync_all();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                    for(int i = 0; i < NumPart; ++i) {
                        if(P[i].Mass <= 0.0) {continue;}
                        P[i].Vel[0] += (MyFloat)dv0;
                        P[i].Vel[1] += (MyFloat)dv1;
                        P[i].Vel[2] += (MyFloat)dv2;
                        if(P[i].Type == 0 && CellP != nullptr && i < N_gas) {
                            CellP[i].VelPred[0] += (MyFloat)dv0;
                            CellP[i].VelPred[1] += (MyFloat)dv1;
                            CellP[i].VelPred[2] += (MyFloat)dv2;
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) && (HYDRO_FIX_MESH_MOTION >= 5)
                            CellP[i].ParticleVel[0] += (MyFloat)dv0;
                            CellP[i].ParticleVel[1] += (MyFloat)dv1;
                            CellP[i].ParticleVel[2] += (MyFloat)dv2;
#endif
                        }
                    }
                }
                gpu_particles_arena_invalidate();
            }
#endif
            bool audit_needed = g_wss.l1_reserved_audit_this_window;
            if(s >= 0 && s < WS_NL1) {
                for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
                    if(g_wss.l1_active_gen[cls] > 0ULL) {
                        const int l1o = ws_l1_op_sub(g_wss.l1_active_regime, cls);
                        ws_l1_sync_gen_counters_sub(l1o, s, g_wss.l1_active_gen[cls]);
                        if(g_wss.l1_audit_due[l1o][s] || g_wss.l1_audit_suspended[l1o][s] ||
                           g_wss.l1_commits_since_audit[l1o][s] == 3LL ||
                           g_wss.l1_commits_since_audit[l1o][s] >= 16LL) {
                            audit_needed = true;
                        }
                    }
                }
            }
            const bool do_l1_audit = cons_ok && (g_ml_whole_state_mode_param == 2) &&
                                     (s >= 0 && s < WS_NL1) && audit_needed;
            if(!cons_ok || do_l1_audit) {
                if(s >= 0 && s < WS_NL1) {
                    if(do_l1_audit) {
                        g_wss.l1_audits[s]++;
                        g_wss.deploy_audit_epoch++;
                        g_wss.l1_pending_audit.active           = true;
                        g_wss.l1_pending_audit.is_l1_standalone = true;
                        g_wss.l1_pending_audit.k_idx            = s;
                        g_wss.l1_pending_audit.t1               = g_wss.l1_t1;
                        g_wss.l1_pending_audit.e_tot_ml         = e_end;
                        g_wss.l1_pending_audit.e_abs_ml         = e_abs_end;
                        for(int d = 0; d < 3; ++d) {g_wss.l1_pending_audit.p_can_ml[d] = p_end[d];}
                        g_wss.l1_pending_audit.p_abs_ml         = p_abs_end;
                        g_wss.l1_pending_audit.samples.clear();
                        /* Use pre-migration staged identity provenance (invariant across endpoint domain_Decomposition!). */
                        ws_l1_snapshot_audit_groups(g_wss.l1_endpoint_prov, g_wss.l1_pending_audit);
                        g_wss.ema_audit_amort_s = 0.85 * g_wss.ema_audit_amort_s + 0.15 * (g_wss.ema_ckpt_s + g_wss.ema_inv_s) / 16.0;
                    } else {
                        g_wss.l1_rej_post[s]++;
                        ws_note_l1_slot_reject(s);
                    }
                }
                if(!ws_restore_rollback_ckpt(g_wss.l1_ckpt_serial)) {
            gizmo_request_controlled_stop(90001099, "ml_whole_state_step: rollback ckpt restore failed", __FILE__, __LINE__, __FUNCTION__);
        }
                return false;
            }
            if(s >= 0 && s < WS_NL1) {
                g_wss.l1_commits_standalone[s]++;
                g_wss.l1_consec_rejects[s] = 0;
                g_wss.l1_backoff_until_substep[s] = 0;
                for(int cls = 0; cls < WS_N_CLASSES; ++cls) {
                    if(g_wss.l1_active_gen[cls] > 0ULL) {
                        const int l1o = ws_l1_op_sub(g_wss.l1_active_regime, cls);
                        ws_l1_sync_gen_counters_sub(l1o, s, g_wss.l1_active_gen[cls]);
                        g_wss.l1_commits_since_audit[l1o][s]++;
                        if(g_wss.l1_commits_since_audit[l1o][s] >= 16LL) {g_wss.l1_audit_due[l1o][s] = true;}
                        if(g_wss.l1_commits_since_audit[l1o][s] >= 32LL) {g_wss.l1_audit_suspended[l1o][s] = true;}
                    }
                }
            }
            ws_invalidate_all_open_captures();
            ws_l1_release_context_only();
            g_wss.ckpt.valid = false;
            ws_sync_coexistence_overrides();
            g_wss.l1_substeps_seen++;
            if((g_wss.l1_substeps_seen % 50) == 0) {ws_emit_summary("periodic");}
            return true;
        }
    }

    if(!g_wss.macro_active) {
        /* 2A. Resolve any pending standalone Mode B L1 audit replay at exact t1 (any Flag_FullStep). */
        if(g_wss.l1_pending_audit.active && All.Ti_Current >= g_wss.l1_pending_audit.t1) {
            const int as = g_wss.l1_pending_audit.k_idx;
            if(All.Ti_Current == g_wss.l1_pending_audit.t1) {
                double m_n = 0.0, p_n[3]{}, pabs_n = 0.0, e_n = 0.0, eabs_n = 0.0;
                ws_compute_global_invariants(m_n, p_n, pabs_n, e_n, eabs_n);
                const double de_aud = fabs(g_wss.l1_pending_audit.e_tot_ml - e_n) / DMAX(eabs_n, 1.0e-30);
                double dp2 = 0.0;
                for(int d = 0; d < 3; ++d) {
                    const double dd = g_wss.l1_pending_audit.p_can_ml[d] - p_n[d];
                    dp2 += dd * dd;
                }
                const double dp_aud = sqrt(dp2) / DMAX(pabs_n, 1.0e-30);
                std::vector<WsL1Participant> covered_parts;
                double l1_dx = 0.0, l1_dv = 0.0, l1_du = 0.0;
                const bool l1_rms_ok = ws_l1_verify_audit_groups(g_wss.l1_pending_audit, covered_parts,
                                                                 l1_dx, l1_dv, l1_du);
                const bool inv_ok = (de_aud <= 0.01 && dp_aud <= 1.0e-4);
                const bool cov_ok = (!covered_parts.empty() &&
                                     covered_parts.size() == g_wss.l1_pending_audit.l1_participants.size());
                const bool aud_ok = inv_ok && l1_rms_ok && cov_ok;
                if(as >= 0 && as < WS_NL1) {
                    if(aud_ok) {
                        g_wss.l1_audit_pass[as]++;
                        for(const auto &p : covered_parts) {
                            if(p.cls >= 0 && p.cls < WS_N_CLASSES && p.s_idx >= 0 && p.s_idx < WS_NL1) {
                                const int l1o = ws_l1_op_sub(p.regime, p.cls);
                                if(g_wss.l1_audit_gen[l1o][p.s_idx] == p.pub_gen) {
                                    g_wss.l1_commits_since_audit[l1o][p.s_idx] = 0;
                                    g_wss.l1_missed_audit_cnt[l1o][p.s_idx]    = 0;
                                    g_wss.l1_audit_due[l1o][p.s_idx]           = false;
                                    g_wss.l1_audit_suspended[l1o][p.s_idx]     = false;
                                }
                            }
                        }
                    } else {
                        if(inv_ok && l1_rms_ok && !cov_ok) {g_wss.l1_audit_drop[as]++;}
                        else                               {g_wss.l1_audit_fail[as]++;}
                        ws_l1_retire_participants(g_wss.l1_pending_audit.l1_participants,
                                                  g_wss.l1_pending_audit.l1_overflow);
                    }
                }
                if(ThisTask == 0) {
                    printf("[ML_WS_STEP] l1_audit: S=%d t1=%lld dE_rel=%.3e dP_rel=%.3e max_rms(dx=%.3e dv=%.3e du=%.3e cov=%zu/%zu) verdict=%s\n",
                           (as >= 0 && as < WS_NL1) ? WS_L1_S_LIST[as] : 0,
                           (long long)g_wss.l1_pending_audit.t1, de_aud, dp_aud,
                           l1_dx, l1_dv, l1_du,
                           covered_parts.size(), g_wss.l1_pending_audit.l1_participants.size(),
                           aud_ok ? "PASS" : ((inv_ok && l1_rms_ok && !cov_ok) ? "LOW_COV_RETIRE" : "FAIL_RETIRE"));
                    fflush(stdout);
                }
            } else {
                /* Native replay skipped exact L1 endpoint t1: count drop, bump miss count & retire at 3 misses. */
                if(as >= 0 && as < WS_NL1) {g_wss.l1_audit_drop[as]++;}
                for(const auto &p : g_wss.l1_pending_audit.l1_participants) {
                    if(p.cls >= 0 && p.cls < WS_N_CLASSES && p.s_idx >= 0 && p.s_idx < WS_NL1) {
                        const int l1o = ws_l1_op_sub(p.regime, p.cls);
                        ws_l1_sync_gen_counters_sub(l1o, p.s_idx, p.pub_gen);
                        g_wss.l1_missed_audit_cnt[l1o][p.s_idx]++;
                        if(g_wss.l1_missed_audit_cnt[l1o][p.s_idx] >= 3) {
                            ws_l1_retire_participants({p}, {});
                        }
                    }
                }
                if(!g_wss.l1_pending_audit.l1_overflow.empty()) {
                    ws_l1_retire_participants({}, g_wss.l1_pending_audit.l1_overflow);
                }
                if(ThisTask == 0) {
                    printf("[ML_WS_STEP] l1_audit: S=%d t1=%lld missed_endpoint(now=%lld full=%d) verdict=DROP\n",
                           (as >= 0 && as < WS_NL1) ? WS_L1_S_LIST[as] : 0,
                           (long long)g_wss.l1_pending_audit.t1, (long long)All.Ti_Current, Flag_FullStep);
                    fflush(stdout);
                }
            }
            g_wss.l1_pending_audit.active = false;
            g_wss.l1_pending_audit.samples.clear();
            g_wss.l1_pending_audit.l1_groups.clear();
            g_wss.l1_pending_audit.l1_participants.clear();
            g_wss.l1_pending_audit.l1_overflow.clear();
            ws_sync_coexistence_overrides();
        }

        /* 2B. Resolve any pending pure-native L0 (+ joint nested L1) audit replay at t_1. */
        if(g_wss.pending_audit.active && All.Ti_Current >= g_wss.pending_audit.t1) {
            const int ak = g_wss.pending_audit.k_idx;
            if(All.Ti_Current == g_wss.pending_audit.t1 && Flag_FullStep == 1) {
                double m_n = 0.0, p_n[3]{}, pabs_n = 0.0, e_n = 0.0, eabs_n = 0.0;
                ws_compute_global_invariants(m_n, p_n, pabs_n, e_n, eabs_n);
                const double de_aud = fabs(g_wss.pending_audit.e_tot_ml - e_n) / DMAX(eabs_n, 1.0e-30);
                double dp2 = 0.0;
                for(int d = 0; d < 3; ++d) {
                    const double dd = g_wss.pending_audit.p_can_ml[d] - p_n[d];
                    dp2 += dd * dd;
                }
                const double dp_aud = sqrt(dp2) / DMAX(pabs_n, 1.0e-30);

                /* Local matched-ID sample RMS across all ranks with global identity uniqueness & minimum coverage. */
                std::vector<WsAuditSample> all_samp;
                std::vector<WsIdentKey> aud_ids;
                std::vector<int> aud_gcnt;
                {
                    const int nb = (int)(g_wss.pending_audit.samples.size() * sizeof(WsAuditSample));
                    std::vector<int> rcnt(NTask, 0), rdisp(NTask, 0);
                    MPI_Allgather(&nb, 1, MPI_INT, rcnt.data(), 1, MPI_INT, MPI_COMM_WORLD);
                    int tot = 0;
                    for(int r = 0; r < NTask; ++r) {rdisp[r] = tot; tot += rcnt[r];}
                    if(tot > 0) {
                        all_samp.resize((size_t)tot / sizeof(WsAuditSample));
                        MPI_Allgatherv(g_wss.pending_audit.samples.empty() ? nullptr : g_wss.pending_audit.samples.data(),
                                       nb, MPI_BYTE, all_samp.data(), rcnt.data(), rdisp.data(), MPI_BYTE, MPI_COMM_WORLD);
                        std::sort(all_samp.begin(), all_samp.end(),
                                  [](const WsAuditSample &a, const WsAuditSample &b) {return ws_ident_less(a.key, b.key);});
                        aud_ids.reserve(all_samp.size());
                        for(const auto &s : all_samp) {aud_ids.push_back(s.key);}
                        aud_ids.erase(std::unique(aud_ids.begin(), aud_ids.end(), ws_ident_eq), aud_ids.end());
                        ws_count_identities_global(aud_ids, aud_gcnt);
                    }
                }
                double loc_err[5] = {0.0, 0.0, 0.0, 0.0, 0.0}; /* sum_dx2, sum_dv2, n_matched, sum_du2, n_gas_matched */
                if(!all_samp.empty()) {
                    for(int i = 0; i < NumPart; ++i) {
                        if(P[i].Mass <= 0.0) {continue;}
                        const WsIdentKey qk{(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number,
                                            (uint64_t)P[i].ID_generation, (int32_t)P[i].Type, 0};
                        auto id_it = std::lower_bound(aud_ids.begin(), aud_ids.end(), qk, ws_ident_less);
                        if(id_it == aud_ids.end() || !ws_ident_eq(*id_it, qk)) {continue;}
                        if(aud_gcnt[(size_t)(id_it - aud_ids.begin())] != 1) {continue;}
                        WsAuditSample q{};
                        q.key = qk;
                        auto it = std::lower_bound(all_samp.begin(), all_samp.end(), q,
                                                   [](const WsAuditSample &a, const WsAuditSample &b) {return ws_ident_less(a.key, b.key);});
                        if(it == all_samp.end() || !ws_ident_eq(it->key, qk)) {continue;}
                        /* Ensure sample itself had unique key at ML endpoint */
                        auto next_it = it + 1;
                        if(next_it != all_samp.end() && ws_ident_eq(next_it->key, qk)) {continue;}
                        double ddx = (double)P[i].Pos[0] - it->pos[0];
                        double ddy = (double)P[i].Pos[1] - it->pos[1];
                        double ddz = (double)P[i].Pos[2] - it->pos[2];
                        NEAREST_XYZ(ddx, ddy, ddz, -1);
                        const double inv_h = 1.0 / DMAX(it->h_scale, 1.0e-30);
                        const double inv_v = 1.0 / DMAX(it->v_scale, 1.0e-30);
                        loc_err[0] += (ddx*ddx + ddy*ddy + ddz*ddz) * inv_h * inv_h;
                        double dv2 = 0.0;
                        for(int d = 0; d < 3; ++d) {
                            const double dv = (double)P[i].Vel[d] - it->vel[d];
                            dv2 += dv * dv;
                        }
                        loc_err[1] += dv2 * inv_v * inv_v;
                        loc_err[2] += 1.0;
                        if(it->has_cell && P[i].Type == 0 && CellP != nullptr && i < N_gas && it->u_int > 0.0) {
                            const double du = ((double)CellP[i].InternalEnergy - it->u_int) / DMAX(it->u_int, 1.0e-30);
                            loc_err[3] += du * du;
                            loc_err[4] += 1.0;
                        }
                    }
                }
                double glob_err[5]{};
                MPI_Allreduce(loc_err, glob_err, 5, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                const double min_cov = all_samp.empty() ? 0.0 : std::max(1.0, 0.5 * (double)all_samp.size());
                const bool cov_ok = (All.TotNumPart <= 0) || (!all_samp.empty() && glob_err[2] >= min_cov);
                const double dx_rms = (glob_err[2] > 0.0) ? sqrt(glob_err[0] / glob_err[2]) : 0.0;
                const double dv_rms = (glob_err[2] > 0.0) ? sqrt(glob_err[1] / glob_err[2]) : 0.0;
                const double du_rms = (glob_err[4] > 0.0) ? sqrt(glob_err[3] / glob_err[4]) : 0.0;

                /* Joint nested L1 verification against the same native replay endpoint. */
                std::vector<WsL1Participant> l1_cov;
                double l1_dx = 0.0, l1_dv = 0.0, l1_du = 0.0;
                const bool l1_rms_ok = ws_l1_verify_audit_groups(g_wss.pending_audit, l1_cov, l1_dx, l1_dv, l1_du);
                const bool l0_ok = cov_ok && (de_aud <= 0.01 && dp_aud <= 1.0e-4 &&
                                              dx_rms <= 0.15 && dv_rms <= 0.15 && du_rms <= 0.15);
                const bool aud_ok = l0_ok && l1_rms_ok;
                if(ak >= 0 && ak < WS_NK_ALL) {
                    if(aud_ok) {
                        g_wss.audit_pass_cnt[ak]++;
                        /* Reset suspension/due counters ONLY for covered nested L1 participants. */
                        for(const auto &p : l1_cov) {
                            if(p.cls >= 0 && p.cls < WS_N_CLASSES && p.s_idx >= 0 && p.s_idx < WS_NL1) {
                                g_wss.l1_audit_pass[p.s_idx]++;
                                const int l1o = ws_l1_op_sub(p.regime, p.cls);
                                if(g_wss.l1_audit_gen[l1o][p.s_idx] == p.pub_gen) {
                                    g_wss.l1_commits_since_audit[l1o][p.s_idx] = 0;
                                    g_wss.l1_missed_audit_cnt[l1o][p.s_idx]    = 0;
                                    g_wss.l1_audit_due[l1o][p.s_idx]           = false;
                                    g_wss.l1_audit_suspended[l1o][p.s_idx]     = false;
                                }
                            }
                        }
                        /* Uncovered suspended nested participants accumulate miss counts and retire at 3. */
                        for(const auto &p : g_wss.pending_audit.l1_participants) {
                            bool was_cov = false;
                            for(const auto &c : l1_cov) {
                                if(c.cls == p.cls && c.s_idx == p.s_idx && c.regime == p.regime && c.pub_gen == p.pub_gen) {was_cov = true; break;}
                            }
                            const int l1o = ws_l1_op_sub(p.regime, p.cls);
                            if(!was_cov && p.cls >= 0 && p.cls < WS_N_CLASSES && p.s_idx >= 0 && p.s_idx < WS_NL1 &&
                               g_wss.l1_audit_gen[l1o][p.s_idx] == p.pub_gen &&
                               g_wss.l1_audit_suspended[l1o][p.s_idx]) {
                                g_wss.l1_missed_audit_cnt[l1o][p.s_idx]++;
                                if(g_wss.l1_missed_audit_cnt[l1o][p.s_idx] >= 3) {
                                    g_wss.l1_audit_drop[p.s_idx]++;
                                    ws_l1_retire_participants({p}, {});
                                }
                            }
                        }
                    } else {
                        /* Isolated blame when L0 passed cleanly and ONLY nested L1 failed:
                         * - Always roll back the window (already done at t0) and retire failing L1 participants.
                         * - If L0 itself failed (!l0_ok), retire BOTH L0 and L1.
                         * - If L0 passed cleanly (l0_ok && !l1_rms_ok), keep L0 unretired and force an
                         *   immediate clean L0-only re-audit on the next L0 window (next_audit_commit = commits). */
                        if(!l0_ok) {
                            if(!cov_ok && l1_rms_ok) {g_wss.audit_drop_cnt[ak]++;}
                            else                     {g_wss.audit_fail_cnt[ak]++;}
                            for(int op = 0; op < WS_N_OPS_L0; ++op) {
                                if(g_wss.pending_audit.audited_gen[op] > 0) {
                                    g_wss.audit_retired_gen[op][ak] = std::max(
                                        g_wss.audit_retired_gen[op][ak], g_wss.pending_audit.audited_gen[op]);
                                }
                            }
                            g_wss.cap_backoff_gap[ak] = 0;
                            g_wss.next_cap_full_step[ak] = 0;
                        } else {
                            g_wss.next_audit_commit[ak] = g_wss.n_macro_commits[ak];
                        }
                        if(!g_wss.pending_audit.l1_participants.empty() || !g_wss.pending_audit.l1_overflow.empty()) {
                            for(const auto &p : g_wss.pending_audit.l1_participants) {
                                if(p.s_idx >= 0 && p.s_idx < WS_NL1) {g_wss.l1_audit_fail[p.s_idx]++;}
                            }
                            ws_l1_retire_participants(g_wss.pending_audit.l1_participants,
                                                      g_wss.pending_audit.l1_overflow);
                        }
                    }
                }
                if(ThisTask == 0) {
                    printf("[ML_WS_STEP] audit: K=%d t1=%lld dE_rel=%.3e dP_rel=%.3e local_rms(dx=%.3e dv=%.3e du=%.3e n=%.0f/%.0f) l1_nested(parts=%zu cov=%zu max_rms=%.3e/%.3e/%.3e) verdict=%s\n",
                           (ak >= 0 && ak < WS_NK_ALL) ? WS_K_LIST[ak] : 0,
                           (long long)g_wss.pending_audit.t1, de_aud, dp_aud,
                           dx_rms, dv_rms, du_rms, glob_err[2], (double)all_samp.size(),
                           g_wss.pending_audit.l1_participants.size(), l1_cov.size(),
                           l1_dx, l1_dv, l1_du,
                           aud_ok ? "PASS" : ((!cov_ok && l1_rms_ok) ? "LOW_COV_RETIRE" : "FAIL_RETIRE"));
                    fflush(stdout);
                }
            } else {
                /* Native replay did not land on exact full-step t1: count drop & conservatively retire L0 + L1. */
                if(ak >= 0 && ak < WS_NK_ALL) {
                    g_wss.audit_drop_cnt[ak]++;
                    for(int op = 0; op < WS_N_OPS_L0; ++op) {
                        if(g_wss.pending_audit.audited_gen[op] > 0) {
                            g_wss.audit_retired_gen[op][ak] = std::max(
                                g_wss.audit_retired_gen[op][ak], g_wss.pending_audit.audited_gen[op]);
                        }
                    }
                    g_wss.cap_backoff_gap[ak] = 0;
                    g_wss.next_cap_full_step[ak] = 0;
                }
                if(!g_wss.pending_audit.l1_participants.empty() || !g_wss.pending_audit.l1_overflow.empty()) {
                    for(const auto &p : g_wss.pending_audit.l1_participants) {
                        if(p.s_idx >= 0 && p.s_idx < WS_NL1) {g_wss.l1_audit_drop[p.s_idx]++;}
                    }
                    ws_l1_retire_participants(g_wss.pending_audit.l1_participants,
                                              g_wss.pending_audit.l1_overflow);
                }
                if(ThisTask == 0) {
                    printf("[ML_WS_STEP] audit: K=%d t1=%lld missed_full_step(now=%lld full=%d) verdict=DROP_RETIRE\n",
                           (ak >= 0 && ak < WS_NK_ALL) ? WS_K_LIST[ak] : 0,
                           (long long)g_wss.pending_audit.t1, (long long)All.Ti_Current, Flag_FullStep);
                    fflush(stdout);
                }
            }
            g_wss.pending_audit.active = false;
            g_wss.pending_audit.samples.clear();
            g_wss.pending_audit.l1_groups.clear();
            g_wss.pending_audit.l1_participants.clear();
            g_wss.pending_audit.l1_overflow.clear();
            ws_sync_coexistence_overrides();
        }
        if(g_ml_whole_state_mode_param == 2) {
            ws_harvest_due_capture_slots();
            ws_l1_harvest_due_capture_slots();
        }
        if(Flag_FullStep == 1) {
            g_wss.n_full_steps_seen++;
            if(g_wss.n_full_steps_seen <= 3 || (g_wss.n_full_steps_seen % 5) == 0) {
                ws_emit_summary("periodic");
            }
        } else {
            g_wss.l1_substeps_seen++;
        }
        return true;
    }

    const int k = g_wss.macro_k_idx;

    /* Interior sub-step of a certified-stratum partial-promotion L0 window: retire woken L0 particles & stay active. */
    if(All.Ti_Current < g_wss.macro_t1) {
        if(!ws_retire_woken_l0_interior()) {
            if(k >= 0 && k < WS_NK_ALL) {
                g_wss.n_macro_rej_post[k]++;
                ws_note_slot_reject(k);
            }
            if(!ws_restore_rollback_ckpt(g_wss.l0_ckpt_serial)) {
            gizmo_request_controlled_stop(90001099, "ml_whole_state_step: rollback ckpt restore failed", __FILE__, __LINE__, __FUNCTION__);
        }
            return false;
        }
        return true;
    }
    if(All.Ti_Current > g_wss.macro_t1) {
        if(k >= 0 && k < WS_NK_ALL) {
            g_wss.n_macro_rej_post[k]++;
            ws_note_slot_reject(k);
        }
        if(!ws_restore_rollback_ckpt(g_wss.l0_ckpt_serial)) {
            gizmo_request_controlled_stop(90001099, "ml_whole_state_step: rollback ckpt restore failed", __FILE__, __LINE__, __FUNCTION__);
        }
        return false;
    }

    /* Native in-step discrete events (SF/merge/split) executed natively at the macro step size;
     * validate physical conservation invariants (mass, canonical momentum, energy) instead of
     * forcing rollback on every star formation event. */
    double m_end = 0.0, p_end[3] = {0.0, 0.0, 0.0}, p_abs_end = 0.0, e_end = 0.0, e_abs_end = 0.0;
    ws_compute_global_invariants(m_end, p_end, p_abs_end, e_end, e_abs_end);
    const double dm_rel = fabs(m_end - g_wss.m_tot_t0) / DMAX(g_wss.m_tot_t0, 1.0e-30);
    double dp_norm = 0.0;
    for(int d = 0; d < 3; ++d) {
        const double dd = p_end[d] - g_wss.p_can_t0[d];
        dp_norm += dd * dd;
    }
    const double dp_pre_rel = sqrt(dp_norm) / DMAX(g_wss.p_abs_t0, 1.0e-30);
    const double de_rel     = fabs(e_end - g_wss.e_tot_t0) / DMAX(g_wss.e_abs_t0, 1.0e-30);
    const double e_lim      = All.ComovingIntegrationOn ? 0.05 : 0.005;
    bool cons_ok = (dm_rel <= 1.0e-10) && (dp_pre_rel <= 1.0e-3) && (de_rel <= e_lim);

    /* Uniform canonical linear momentum projection on isolated/periodic boxes without external gravity */
#if defined(BOX_PERIODIC) && !defined(GRAVITY_ANALYTIC)
    if(cons_ok && m_end > 0.0) {
        const double dv0 = (g_wss.p_can_t0[0] - p_end[0]) / m_end;
        const double dv1 = (g_wss.p_can_t0[1] - p_end[1]) / m_end;
        const double dv2 = (g_wss.p_can_t0[2] - p_end[2]) / m_end;
        if(ws_can_run_gpu_inplace(NumPart)) {
            particle_data *kp = P;
            gas_cell_data *kc = CellP;
            const int ngas = N_gas;
            Kokkos::parallel_for("ws_l0_mom_proj_gpu", Kokkos::RangePolicy<int>(0, NumPart),
                KOKKOS_LAMBDA(const int i) {
                    if(kp[i].Mass <= 0.0) {return;}
                    kp[i].Vel[0] += (MyFloat)dv0;
                    kp[i].Vel[1] += (MyFloat)dv1;
                    kp[i].Vel[2] += (MyFloat)dv2;
                    if(kp[i].Type == 0 && kc != nullptr && i < ngas) {
                        kc[i].VelPred[0] += (MyFloat)dv0;
                        kc[i].VelPred[1] += (MyFloat)dv1;
                        kc[i].VelPred[2] += (MyFloat)dv2;
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) && (HYDRO_FIX_MESH_MOTION >= 5)
                        kc[i].ParticleVel[0] += (MyFloat)dv0;
                        kc[i].ParticleVel[1] += (MyFloat)dv1;
                        kc[i].ParticleVel[2] += (MyFloat)dv2;
#endif
                    }
                });
            Kokkos::DefaultExecutionSpace().fence("ws_l0_mom_proj_done");
        } else {
            gizmo_gpu_sync_all();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for(int i = 0; i < NumPart; ++i) {
                if(P[i].Mass <= 0.0) {continue;}
                P[i].Vel[0] += (MyFloat)dv0;
                P[i].Vel[1] += (MyFloat)dv1;
                P[i].Vel[2] += (MyFloat)dv2;
                if(P[i].Type == 0 && CellP != nullptr && i < N_gas) {
                    CellP[i].VelPred[0] += (MyFloat)dv0;
                    CellP[i].VelPred[1] += (MyFloat)dv1;
                    CellP[i].VelPred[2] += (MyFloat)dv2;
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) && (HYDRO_FIX_MESH_MOTION >= 5)
                    CellP[i].ParticleVel[0] += (MyFloat)dv0;
                    CellP[i].ParticleVel[1] += (MyFloat)dv1;
                    CellP[i].ParticleVel[2] += (MyFloat)dv2;
#endif
                }
            }
        }
        gpu_particles_arena_invalidate();
    }
#endif

    /* Advancing L0 audit schedule + nested L1 audit triggers (due/suspended/forced). */
    bool nested_l1_due = g_wss.l0_audit_forced_this_window;
    for(const auto &p : g_wss.l0_nested_prov.participants) {
        if(p.cls >= 0 && p.cls < WS_N_CLASSES && p.s_idx >= 0 && p.s_idx < WS_NL1) {
            const int l1o = ws_l1_op_sub(p.regime, p.cls);
            if(g_wss.l1_audit_gen[l1o][p.s_idx] == p.pub_gen &&
               (g_wss.l1_audit_due[l1o][p.s_idx] || g_wss.l1_audit_suspended[l1o][p.s_idx])) {
                nested_l1_due = true;
                break;
            }
        }
    }
    const bool l0_sched_due = (k >= 0 && k < WS_NK_ALL) && (g_wss.n_macro_commits[k] >= g_wss.next_audit_commit[k]);
    const bool do_audit = cons_ok && (g_ml_whole_state_mode_param == 2) &&
                          (k >= 0 && k < WS_NK_ALL) && (l0_sched_due || nested_l1_due);

    if(!cons_ok || do_audit) {
        if(k >= 0 && k < WS_NK_ALL) {
            if(do_audit) {
                g_wss.n_macro_audits[k]++;
                if(l0_sched_due) {g_wss.next_audit_commit[k] += 16LL * (long long)g_wss.macro_K;}
                g_wss.deploy_audit_epoch++;
                g_wss.pending_audit.active           = true;
                g_wss.pending_audit.is_l1_standalone = false;
                g_wss.pending_audit.k_idx            = k;
                for(int op = 0; op < WS_N_OPS_L0; ++op) {
                    g_wss.pending_audit.audited_gen[op] = g_wss.last_pub_gen[op][k];
                }
                g_wss.pending_audit.t1          = g_wss.macro_t1;
                g_wss.pending_audit.e_tot_ml    = e_end;
                g_wss.pending_audit.e_abs_ml    = e_abs_end;
                for(int d = 0; d < 3; ++d) {g_wss.pending_audit.p_can_ml[d] = p_end[d];}
                g_wss.pending_audit.p_abs_ml    = p_abs_end;
                /* Snapshot up to 256 local particles at the ML endpoint for local matched-ID audit comparison. */
                g_wss.pending_audit.samples.clear();
                if(NumPart > 0) {
                    const int n_loc_cap = std::max(1, 256 / std::max(1, NTask));
                    const int step_s = std::max(1, NumPart / n_loc_cap);
                    for(int i = 0; i < NumPart && (int)g_wss.pending_audit.samples.size() < n_loc_cap; i += step_s) {
                        if(P[i].Mass <= 0.0) {continue;}
                        WsAuditSample s{};
                        s.key = {(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number,
                                 (uint64_t)P[i].ID_generation, (int32_t)P[i].Type, 0};
                        s.has_cell = (P[i].Type == 0 && CellP != nullptr && i < N_gas) ? 1 : 0;
                        for(int d = 0; d < 3; ++d) {
                            s.pos[d] = (double)P[i].Pos[d];
                            s.vel[d] = (double)P[i].Vel[d];
                        }
                        s.u_int = s.has_cell ? (double)CellP[i].InternalEnergy : 0.0;
                        const int tp = (P[i].Type >= 0 && P[i].Type < 6) ? P[i].Type : 0;
                        s.h_scale = DMAX((double)P[i].KernelRadius, DMAX(g_wss.h_med_type[tp], 1.0e-30));
                        s.v_scale = DMAX(g_wss.v_rms_type[tp], 1.0e-30);
                        g_wss.pending_audit.samples.push_back(s);
                    }
                }
                /* Snapshot nested L1 provenance groups at the ML endpoint BEFORE rollback! */
                ws_l1_snapshot_audit_groups(g_wss.l0_nested_prov, g_wss.pending_audit);
            } else {
                g_wss.n_macro_rej_post[k]++;
                ws_note_slot_reject(k);
            }
        }
        if(!ws_restore_rollback_ckpt(g_wss.l0_ckpt_serial)) {
            gizmo_request_controlled_stop(90001099, "ml_whole_state_step: rollback ckpt restore failed", __FILE__, __LINE__, __FUNCTION__);
        }
        return false;
    }

    if(k >= 0 && k < WS_NK_ALL) {
        g_wss.n_macro_commits[k]++;
        g_wss.consec_rejects[k] = 0;
        g_wss.backoff_until_full_step[k] = 0;
    }
    /* Invalidate any open capture windows on macro-step commit so training data is 100% pure native. */
    ws_invalidate_all_open_captures();
    ws_sync_coexistence_overrides();
    g_wss.macro_active                = false;
    g_wss.macro_all_promoted          = false;
    g_wss.exp_state_ready             = false;
    g_wss.l0_hermite_epoch            = 0ULL;
    g_wss.l1_hermite_epoch            = 0ULL;
    g_wss.macro_abort_pending         = false;
    g_wss.macro_local_mut_abort       = false;
    g_wss.l1_local_mut_abort          = false;
    g_wss.l0_audit_forced_this_window = false;
    g_wss.l0_nested_prov.clear();
    g_wss.y_res_valid_n               = 0;
    g_wss.promoted_mask.clear();
    ws_clear_k1_hermite_ids();
    g_wss.ckpt.valid                  = false;
    g_wss.n_full_steps_seen++;
    if(g_wss.n_full_steps_seen <= 3 || (g_wss.n_full_steps_seen % 5) == 0) {
        ws_emit_summary("periodic");
    }
    return true;
}

void ml_whole_state_step_finalize(void)
{
    if(g_wss.finalized) {return;}
    g_wss.finalized = true;
    ml_neural_pot::release_workspace();
#ifdef BOX_SHEARING
    g_wss.pre_coriolis_grav.clear();
#endif
    if(g_wss.d_ro_bins)      {gizmo_gpu_free_device(g_wss.d_ro_bins);      g_wss.d_ro_bins      = nullptr;}
    if(g_wss.d_ro_ti)        {gizmo_gpu_free_device(g_wss.d_ro_ti);        g_wss.d_ro_ti        = nullptr;}
    if(g_wss.d_dk_tables)    {gizmo_gpu_free_shared(g_wss.d_dk_tables);    g_wss.d_dk_tables    = nullptr;}
    if(g_wss.d_eval_x)       {gizmo_gpu_free_device(g_wss.d_eval_x);       g_wss.d_eval_x       = nullptr;}
    if(g_wss.d_eval_y)       {gizmo_gpu_free_device(g_wss.d_eval_y);       g_wss.d_eval_y       = nullptr;}
    if(g_wss.d_eval_ood)     {gizmo_gpu_free_device(g_wss.d_eval_ood);     g_wss.d_eval_ood     = nullptr;}
    if(g_wss.d_eval_basis)   {gizmo_gpu_free_device(g_wss.d_eval_basis);   g_wss.d_eval_basis   = nullptr;}
    if(g_wss.d_eval_feat_ok) {gizmo_gpu_free_device(g_wss.d_eval_feat_ok); g_wss.d_eval_feat_ok = nullptr;}
    if(g_wss.d_eval_all_act) {gizmo_gpu_free_device(g_wss.d_eval_all_act); g_wss.d_eval_all_act = nullptr;}
    if(g_wss.d_ident_ids)    {gizmo_gpu_free_device(g_wss.d_ident_ids);    g_wss.d_ident_ids    = nullptr;}
    if(g_wss.d_ident_counts) {gizmo_gpu_free_device(g_wss.d_ident_counts); g_wss.d_ident_counts = nullptr;}
    if(g_wss.d_ident_bloom)  {gizmo_gpu_free_device(g_wss.d_ident_bloom);  g_wss.d_ident_bloom  = nullptr;}
    for(int op = 0; op < WS_N_OPS_L0; ++op) {g_wss.d_eval_op_idx[op].release();}
    g_wss.d_ro_cap    = 0;
    g_wss.d_ident_cap = 0;
    g_wss.ckpt.P_buf.release();
    g_wss.ckpt.CellP_buf.release();
    g_wss.promoted_mask.release();
    g_wss.y_res_host.release();
    g_wss.y_res_valid_n = 0;
    g_wss.l1_pos_of_slot.clear();
    g_wss.l1_pos_mark.clear();
    g_wss.l1_pos_stamp = 0u;
    g_wss.l1_ro_idx.clear();
    g_wss.l1_ro_bins.clear();
    g_wss.l1_ro_ti.clear();
    g_wss.l1_active_idx.clear();
    g_wss.l1_own_state.clear();
    g_wss.l1_stratum_of.clear();
    g_wss.l1_y_res.clear();
    g_wss.l1_assign_mark.clear();
    g_wss.l0_nested_prov.clear();
    g_wss.l1_endpoint_prov.clear();
    g_wss.l1_pending_audit.samples.clear();
    g_wss.l1_pending_audit.l1_groups.clear();
    g_wss.l1_pending_audit.l1_participants.clear();
    g_wss.l1_pending_audit.l1_overflow.clear();
    for(int s = 0; s < WS_NL1; ++s) {
        g_wss.l1_cap_slots[s].rows.clear();
        g_wss.l1_cap_slots[s].global_keys.clear();
    }
    g_wss.l0_hermite_epoch = 0ULL;
    g_wss.l1_hermite_epoch = 0ULL;
    ws_clear_k1_hermite_ids();
    ml_op_cooling_set_native_only_override(false);

    if(g_ml_whole_state_mode_param >= 2) {
        ws_emit_summary("final");
    }
    if(g_wss.node_comm != MPI_COMM_NULL) {
        MPI_Comm_free(&g_wss.node_comm);
        g_wss.node_comm = MPI_COMM_NULL;
    }
}

#endif /* ML_NEURAL_POTENTIAL */
