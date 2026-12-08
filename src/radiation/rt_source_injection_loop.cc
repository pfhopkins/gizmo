/* radiation/rt_source_injection_loop.cc — host hooks + runner wrapper +
 * ghost-writeback manifest for RtSrcInjectionSpec.
 *
 * Inline pair body (rt_source_injection_pair_body), structs, and
 * KOKKOS_INLINE_FUNCTION Spec hooks live in rt_source_injection_loop.h so they
 * inline from device kernels (Mode A) and host walkers (Mode B).
 * This translation unit holds host-only hooks: search_radius,
 * populate_call_scalars (NlrCommonScalars common), populate/cleanup_device_context
 * (UVM staging), apply_active_writeback (no-op), merge_accum, ghost-writeback
 * manifest + lifecycle hooks, rt_source_injection_fill_local
 * (the per-source host pack — SSOT), and the non-template wrapper
 * `rt_source_injection_run_loop` (the only entry point from the host
 * orchestration TU in radiation/rt_source_injection.cc).
 *
 * rt_source_injection. Written by Phil Hopkins
 * (phopkins@caltech.edu) for GIZMO.
 */

#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <Kokkos_Core.hpp>

#include "../declarations/gpu_all_mirror.h"      /* per-TU AllDeviceMirror — must precede allvars.h */
#include "../declarations/allvars.h"
#include "../declarations/gpu_numeric_macros.h"
#include "../core/proto.h"
#include "../mesh/kernel.h"                       /* MUST precede rt_source_injection_loop.h (no include guards) */
#include "../mesh/ghost_writeback.h"
#include "../mesh/ghost_writeback_ops.h"
#include "rt_source_injection_loop.h"
#include "rt_source_injection_loop_api.h"

#ifdef RT_SOURCE_INJECTION

#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
static int *s_rt_touched_local_gas=nullptr;
static int *s_rt_n_touched_local_gas=nullptr;
static unsigned int *s_rt_touched_epoch=nullptr;
static int s_rt_touched_capacity=0;
static unsigned int s_rt_epoch=0;

void rt_source_injection_release_touched_tracker(void)
{
    if(s_rt_touched_local_gas) Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(s_rt_touched_local_gas);
    if(s_rt_n_touched_local_gas) Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(s_rt_n_touched_local_gas);
    if(s_rt_touched_epoch) Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(s_rt_touched_epoch);
    s_rt_touched_local_gas=nullptr; s_rt_n_touched_local_gas=nullptr; s_rt_touched_epoch=nullptr;
    s_rt_touched_capacity=0; s_rt_epoch=0;
}

static int rt_source_injection_begin_touched_tracker(void)
{
    if(N_gas>s_rt_touched_capacity || !s_rt_touched_local_gas || !s_rt_n_touched_local_gas || !s_rt_touched_epoch) {
        rt_source_injection_release_touched_tracker();
        const int capacity=IMAX(N_gas,1);
        s_rt_touched_local_gas=(int *)gizmo_gpu_alloc_shared((size_t)capacity*sizeof(int),"rt_source_touched");
        s_rt_n_touched_local_gas=(int *)gizmo_gpu_alloc_shared(sizeof(int),"rt_source_n_touched");
        s_rt_touched_epoch=(unsigned int *)gizmo_gpu_alloc_shared((size_t)capacity*sizeof(unsigned int),"rt_source_epoch");
        if(!s_rt_touched_local_gas || !s_rt_n_touched_local_gas || !s_rt_touched_epoch) {
            rt_source_injection_release_touched_tracker();
            gizmo_request_controlled_stop(7730,"radiation source injection: could not allocate the touched-cell tracker",__FILE__,__LINE__,__FUNCTION__);
            return 0;
        }
        std::memset(s_rt_touched_epoch,0,(size_t)capacity*sizeof(unsigned int));
        s_rt_touched_capacity=capacity;
    }
    if(++s_rt_epoch==0) {
        std::memset(s_rt_touched_epoch,0,(size_t)s_rt_touched_capacity*sizeof(unsigned int));
        s_rt_epoch=1;
    }
    *s_rt_n_touched_local_gas=0;
    return 1;
}

static void rt_source_injection_record_touched_host(int j)
{
    if(j<0 || j>=N_gas || !s_rt_touched_epoch || s_rt_touched_epoch[j]==s_rt_epoch) return;
    s_rt_touched_epoch[j]=s_rt_epoch;
    const int slot=(*s_rt_n_touched_local_gas)++;
    if(slot<s_rt_touched_capacity) s_rt_touched_local_gas[slot]=j;
}
#endif

/* ============================================================================
 * ACTIVE PREDICATE — defensive only.
 *
 * The toplevel in rt_source_injection.cc builds the active list directly via
 * the canonical rt_sourceinjection_active_check chain (whose Type-validity
 * SSOT is rt_get_source_luminosity, see rt_utilities.cc:57). This predicate is
 * a runner-template requirement and a belt-and-suspenders re-check; it is
 * NEVER called by nlr_build_active_list for this Spec (toplevel hands the
 * runner a pre-built active list via Aux).
 * ========================================================================== */
bool RtSrcInjectionSpec::is_active(int i)
{
    if (P[i].Type == 0)                        return false;   /* sources are non-gas */
    if (P[i].KernelRadius <= 0)                return false;
    if (P[i].NumNgb <= 0)                      return false;
    if (P[i].Mass <= 0)                        return false;
    if (P[i].KernelSum_Around_RT_Source <= 0)  return false;
    return true;
}

/* ============================================================================
 * SEARCH RADIUS
 *
 * The source's own un-scaled KernelRadius. The pair kernel accepts a gas
 * neighbor when r < h_i OR (under angle-weighting) r < h_j, so discovery must
 * cover both the i-side reach (h_i) and the j-side reach (gas whose own kernel
 * reaches the source). The SYMMETRIC search discovers the j-side (r < h_j)
 * reach independently, so the source radius does NOT need to be inflated to
 * find large-h_j gas. A one-sided search that lacks j-side discovery must
 * over-search to ~3*h_i to approximate it; for sparse sources with large
 * h_i that inflation imports a 27x shell of candidates the pair kernel then
 * rejects, and can engulf a whole distant mass concentration.
 * ========================================================================== */
double RtSrcInjectionSpec::search_radius(const neighbor_loop_args& args,
                                         int active_slot, int i)
{
    const Aux *aux = nlr_aux<RtSrcInjectionSpec>(args);
    double h = 0;
    if (aux != nullptr && aux->host_locals != nullptr) {
        h = (double)aux->host_locals[active_slot].KernelRadius;
    } else {
        h = (double)args.P[i].KernelRadius;   /* fallback; shouldn't fire in production */
    }
    return h;
}

/* ============================================================================
 * CALL SCALARS
 *
 * Minimal: the pair kernel reads All.* directly via the per-TU
 * AllDeviceMirror (see reference_all_mirror_design.md). Only the
 * runner-required NlrCommonScalars snapshot is pre-evaluated host-side.
 * ========================================================================== */
RtSrcInjectionSpec::CallScalars
RtSrcInjectionSpec::populate_call_scalars(const neighbor_loop_args& /*args*/)
{
    RtSrcInjCallScalars scalars;
    scalars.common = nlr_common_scalars_from_all();
    return scalars;
}

/* ============================================================================
 * DEVICE-CONTEXT LIFECYCLE (UVM staging of per-active host pack)
 * ========================================================================== */
void RtSrcInjectionSpec::populate_device_context(const neighbor_loop_args& args,
                                                  DeviceContext& ctx)
{
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
    ctx.touched_local_gas=s_rt_touched_local_gas;
    ctx.n_touched_local_gas=s_rt_n_touched_local_gas;
    ctx.touched_epoch=s_rt_touched_epoch;
    ctx.touched_capacity=s_rt_touched_capacity;
    ctx.num_local_gas=N_gas;
    ctx.epoch=s_rt_epoch;
#endif

    Aux *aux = nlr_aux<RtSrcInjectionSpec>(args);
    const int N = args.num_active;
    if (N <= 0 || aux == nullptr || aux->host_locals == nullptr) {
        ctx.per_active_local = nullptr;
        return;
    }
    RtSrcLocalIn *uvm = (RtSrcLocalIn *)
        gizmo_gpu_alloc_shared((size_t) N * sizeof(RtSrcLocalIn), NULL);
    if(!uvm) {
        ctx.per_active_local = nullptr;
        ctx.populate_failed = 1;
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "radiation source injection: could not stage %d active sources (%.1f MB); "
                 "no photons are injected",
                 N, (double)((size_t) N * sizeof(RtSrcLocalIn)) / (1024.0 * 1024.0));
        gizmo_request_controlled_stop(7729, msg, __FILE__, __LINE__, __FUNCTION__);
        return;
    }
    std::memcpy(uvm, aux->host_locals, N * sizeof(RtSrcLocalIn));
    ctx.per_active_local = uvm;
}

void RtSrcInjectionSpec::cleanup_device_context(const neighbor_loop_args& /*args*/,
                                                 DeviceContext& ctx)
{
    if (ctx.per_active_local) {
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(
            const_cast<RtSrcLocalIn *>(ctx.per_active_local));
        ctx.per_active_local = nullptr;
    }
}

/* ============================================================================
 * SOURCE-SIDE HOST WRITEBACK — no-op.
 *
 * The legacy rt_source_injection has no post-runner source-side mutation.
 * P[i].Sink_accreted_photon_energy clearing happens during pre-runner host fill
 * (rt_source_injection_fill_local below), not here.
 * ========================================================================== */
void RtSrcInjectionSpec::apply_active_writeback(const neighbor_loop_args& /*args*/,
                                                 int /*active_slot*/, int /*i*/,
                                                 const AccumData& /*accum*/)
{
    /* intentionally empty */
}


/* ============================================================================
 * HOST-FILL HELPER (SSOT)
 *
 * Per-source host pre-fill. Reads P_host[i] and CellP_host[i]; under
 * RT_REINJECT_ACCRETED_PHOTONS+Type==5 also clears
 * P_host[i].Sink_accreted_photon_energy after capture (deterministic
 * host-serial mutation; safe by construction — called once per active source
 * from the toplevel pre-runner build loop).
 *
 * Logic mirrors the retired rt_src_local_fill in rt_source_injection_gpu.cc
 * verbatim; renamed to rt_source_injection_fill_local for naming consistency
 * with the rest of the runner-port surface (mechfb_local_fill,
 * thermal_fb_local_fill, radfb_rp_local_fill).
 * ========================================================================== */
void rt_source_injection_fill_local(int i,
                                     struct particle_data *P_host,
                                     struct gas_cell_data *CellP_host,
                                     struct RtSrcLocalIn *loc)
{
    loc->Pos                         = P_host[i].Pos;
    loc->KernelRadius                = P_host[i].KernelRadius;
    loc->KernelSum_Around_RT_Source  = P_host[i].KernelSum_Around_RT_Source;
#if defined(RT_SINK_ANGLEWEIGHT_PHOTON_INJECTION)
    loc->Is_Sink                     = (P_host[i].Type == 5) ? 1 : 0;
#endif

    double lum[N_RT_FREQ_BINS];
    int active_check = rt_get_source_luminosity(i, 0, lum, P_host, CellP_host);

    double dt = 1.;
#if defined(RT_INJECT_PHOTONS_DISCRETELY) || (defined(CBE_INTEGRATOR_RAD_OWN_MESH) && !defined(CBE_INTEGRATOR_ON_GAS_MESH))
    dt = get_particle_feedback_timestep_in_physical(i, P_host);
#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
    if (P_host[i].Type == 5) { dt = P_host[i].dt_since_last_gas_search; }
#endif
#endif
#if defined(RT_INJECT_PHOTONS_DISCRETELY)
#if defined(RT_EVOLVE_FLUX)
    for (int k = 0; k < 3; k++) {
        if (P_host[i].Type == 0) { loc->Vel[k] = CellP_host[i].VelPred[k]; }
        else                     { loc->Vel[k] = P_host[i].Vel[k]; }
    }
#endif
#endif
    for (int k = 0; k < N_RT_FREQ_BINS; k++) {
        if (P_host[i].Type == 0 || active_check == 0) { loc->Luminosity[k] = 0; }
        else                                          { loc->Luminosity[k] = lum[k] * dt; }
    }
#ifdef RT_REINJECT_ACCRETED_PHOTONS
    loc->Reinjected_Energy = 0;
    if (P_host[i].Type == 5 && active_check) {
        loc->Luminosity[N_RT_FREQ_BINS - 1] += P_host[i].Sink_accreted_photon_energy;
        loc->Reinjected_Energy = P_host[i].Sink_accreted_photon_energy;
        P_host[i].Sink_accreted_photon_energy = 0;
    }
#endif
#if defined(RT_REPROCESS_INJECTED_PHOTONS) && defined(RT_CHEM_PHOTOION)
    loc->Dt = dt;
    if (P_host[i].Type > 0) { loc->Density = P_host[i].DensityAroundParticle; }
    else                    { loc->Density = CellP_host[i].Density; }
#endif
}

/* ============================================================================
 * GHOST-WRITEBACK MANIFEST
 *
 * Translates EVERY #ifdef branch from the retired
 * mesh/ghost_writeback.cc::ghost_writeback_rtsrcinjection (cleanup commit
 * retires the legacy bespoke snapshot-diff). No `#error "<flag> port pending"`
 * placeholders (per feedback_port_all_branches_no_error_endstate.md).
 *
 * GRAIN_RDI_TESTPROBLEM_LIVE_RADIATION_INJECTION intentionally does NOT
 * appear here. The legacy in-kernel atomic_exchange branch used assignment
 * semantics that are incompatible with the additive ghost-writeback bundle;
 * its testproblem boundary condition is now imposed by an owner-side post-
 * runner fixup in rt_source_injection.cc (see
 * rt_source_injection_apply_grain_rdi_boundary_fixup there). Local owner-side
 * mutation; no MPI semantics involved.
 * ========================================================================== */

#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
namespace rt_source_touched_writeback_detail {
struct Ctx { double *energy_snapshot; };
struct Wire { int home_index; };
static Ctx s_ctx{nullptr};

static double ghost_energy(int j)
{
    double e=0;
    for(int kf=0;kf<N_RT_FREQ_BINS;kf++) for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) e+=CellP[j].CBE_Rad_moments[kf][kb][0];
    return e;
}

static void snapshot_fn(void *vctx,int num_ghosts,int num_local)
{
    Ctx *ctx=static_cast<Ctx *>(vctx);
    if(num_ghosts<=0) return;
    ctx->energy_snapshot=(double *)malloc((size_t)num_ghosts*sizeof(double));
    if(!ctx->energy_snapshot) { endrun(7732); return; }
    for(int g=0;g<num_ghosts;g++) ctx->energy_snapshot[g]=ghost_energy(num_local+g);
}

static int delta_for_ghost_fn(void *vctx,int g,int num_local)
{
    Ctx *ctx=static_cast<Ctx *>(vctx);
    return ctx->energy_snapshot && ghost_energy(num_local+g)!=ctx->energy_snapshot[g];
}

static void pack_fn(void *,int g,int,void *out)
{
    static_cast<Wire *>(out)->home_index=ghost_get_home_index()[g];
}

static void apply_fn(void *,const void *in)
{
    rt_source_injection_record_touched_host(static_cast<const Wire *>(in)->home_index);
}

static void cleanup_fn(void *vctx)
{
    Ctx *ctx=static_cast<Ctx *>(vctx);
    if(ctx->energy_snapshot) free(ctx->energy_snapshot);
    ctx->energy_snapshot=nullptr;
}

static const ghost_writeback_callback callback={sizeof(Wire),snapshot_fn,delta_for_ghost_fn,pack_fn,apply_fn,cleanup_fn,&s_ctx};
}
#endif

#if defined(CBE_INTEGRATOR_RAD_OWN_MESH) && !defined(CBE_INTEGRATOR_ON_GAS_MESH)
namespace rt_source_packet_writeback_detail {
struct State {MyFloat m[N_RT_FREQ_BINS][CBE_INTEGRATOR_NBASIS][9],mp[N_RT_FREQ_BINS][CBE_INTEGRATOR_NBASIS][9];
#ifdef RT_INFRARED
    MyFloat s[CBE_INTEGRATOR_NBASIS],sp[CBE_INTEGRATOR_NBASIS];
#endif
};
struct Wire {int home;State d;};struct Ctx {State *snap;};static Ctx ctx{nullptr};
static void load(int j,State &x){memcpy(x.m,P[j].CBE_Rad_moments,sizeof(x.m));memcpy(x.mp,P[j].CBE_Rad_moments_pred,sizeof(x.mp));
#ifdef RT_INFRARED
memcpy(x.s,P[j].CBE_Rad_IR_S,sizeof(x.s));memcpy(x.sp,P[j].CBE_Rad_IR_S_pred,sizeof(x.sp));
#endif
}
static void snapshot(void *v,int ng,int nl){Ctx*c=(Ctx*)v;if(ng<=0)return;c->snap=(State*)malloc((size_t)ng*sizeof(State));if(!c->snap){endrun(7733);return;}for(int g=0;g<ng;g++)load(nl+g,c->snap[g]);}
static int changed(void *v,int g,int nl){Ctx*c=(Ctx*)v;if(!c->snap)return 0;State x;load(nl+g,x);return memcmp(&x,&c->snap[g],sizeof(x))!=0;}
static void pack(void *v,int g,int nl,void*out){Wire&w=*(Wire*)out;w.home=ghost_get_home_index()[g];State x;load(nl+g,x);const State&b=((Ctx*)v)->snap[g];MyFloat *d=(MyFloat*)&w.d,*p=(MyFloat*)&x,*q=(MyFloat*)&b;for(size_t k=0;k<sizeof(State)/sizeof(MyFloat);k++)d[k]=p[k]-q[k];}
static void apply(void*,const void*in){const Wire&w=*(const Wire*)in;for(int f=0;f<N_RT_FREQ_BINS;f++)for(int m=0;m<CBE_INTEGRATOR_NBASIS;m++)for(int k=0;k<9;k++){P[w.home].CBE_Rad_moments[f][m][k]+=w.d.m[f][m][k];P[w.home].CBE_Rad_moments_pred[f][m][k]+=w.d.mp[f][m][k];}
#ifdef RT_INFRARED
for(int m=0;m<CBE_INTEGRATOR_NBASIS;m++){P[w.home].CBE_Rad_IR_S[m]+=w.d.s[m];P[w.home].CBE_Rad_IR_S_pred[m]+=w.d.sp[m];}
#endif
}
static void cleanup(void*v){Ctx*c=(Ctx*)v;free(c->snap);c->snap=nullptr;}
static const ghost_writeback_callback callback={sizeof(Wire),snapshot,changed,pack,apply,cleanup,&ctx};
}
#endif

GHOST_WRITEBACK_BUNDLE_BEGIN(rtsrcinjection)
#if defined(CBE_INTEGRATOR_RAD_OWN_MESH) && !defined(CBE_INTEGRATOR_ON_GAS_MESH)
    &rt_source_packet_writeback_detail::callback,
#endif
#if !(defined(CBE_INTEGRATOR_RAD_OWN_MESH) && !defined(CBE_INTEGRATOR_ON_GAS_MESH))
#if !defined(RT_INJECT_PHOTONS_DISCRETELY)
    GHOST_WRITEBACK_GAS_ADD_ARRAY(Rad_Je, N_RT_FREQ_BINS)
#else
    GHOST_WRITEBACK_GAS_ADD_ARRAY(Rad_E_gamma, N_RT_FREQ_BINS)
#ifdef RT_EVOLVE_ENERGY
    GHOST_WRITEBACK_GAS_ADD_ARRAY(Rad_E_gamma_Pred, N_RT_FREQ_BINS)
#endif
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
    GHOST_WRITEBACK_GAS_ADD_3D(CBE_Rad_moments, N_RT_FREQ_BINS, CBE_INTEGRATOR_NBASIS, 9)
    GHOST_WRITEBACK_GAS_ADD_3D(CBE_Rad_moments_pred, N_RT_FREQ_BINS, CBE_INTEGRATOR_NBASIS, 9)
#ifdef RT_INFRARED
    GHOST_WRITEBACK_GAS_ADD_ARRAY(CBE_Rad_IR_S, CBE_INTEGRATOR_NBASIS)
    GHOST_WRITEBACK_GAS_ADD_ARRAY(CBE_Rad_IR_S_pred, CBE_INTEGRATOR_NBASIS)
#endif
    &rt_source_touched_writeback_detail::callback,
#endif
#ifdef RT_EVOLVE_INTENSITIES
    GHOST_WRITEBACK_GAS_ADD_2D(Rad_Intensity,      N_RT_FREQ_BINS, N_RT_INTENSITY_BINS)
    GHOST_WRITEBACK_GAS_ADD_2D(Rad_Intensity_Pred, N_RT_FREQ_BINS, N_RT_INTENSITY_BINS)
#endif
#ifdef RT_EVOLVE_FLUX
    GHOST_WRITEBACK_GAS_ADD_VEC3_ARRAY(Rad_Flux,      N_RT_FREQ_BINS)
    GHOST_WRITEBACK_GAS_ADD_VEC3_ARRAY(Rad_Flux_Pred, N_RT_FREQ_BINS)
#endif
#endif
#if defined(RT_INJECT_PHOTONS_DISCRETELY_ADD_MOMENTUM_FOR_LOCAL_EXTINCTION) && !defined(RT_DISABLE_RAD_PRESSURE)
    GHOST_WRITEBACK_PARTICLE_ADD_VEC3(Vel)
    GHOST_WRITEBACK_PARTICLE_ADD_VEC3(dp)
    GHOST_WRITEBACK_GAS_ADD_VEC3(VelPred)
#endif
#endif /* gas-target source injection */
GHOST_WRITEBACK_BUNDLE_END(rtsrcinjection)

/* ghost_write_detector_begin/end: runner default (loop_name = "rtsrcinjection"). */

void RtSrcInjectionSpec::ghost_writeback_begin(const neighbor_loop_args& /*args*/,
                                                 const NeighborLoopPlan& /*plan*/)
{
    ghost_writeback_begin_bundle(rtsrcinjection_ghost_writeback_bundle_ptr());
}

void RtSrcInjectionSpec::ghost_writeback_end(const neighbor_loop_args& /*args*/,
                                               const NeighborLoopPlan& /*plan*/)
{
#ifdef CBE_INTEGRATOR_RADIATION
    Kokkos::fence();
#endif
    ghost_writeback_end_bundle(rtsrcinjection_ghost_writeback_bundle_ptr());
}

/* This Spec accumulates nothing per active: the real j-side writes are
 * atomic_add direct in the pair kernel, and are carried cross-rank by the
 * per-field ghost-writeback bundle above. */

/* ============================================================================
 * RUNNER WRAPPER (non-template)
 *
 * The only entry point from the host TU (radiation/rt_source_injection.cc).
 * Keeps Kokkos / runner-template instantiation isolated to this GPU TU; the
 * host TU sees only the forward decl in rt_source_injection_loop_api.h.
 *
 * Caller pre-conditions:
 *   - active_src + host_locals are toplevel-owned buffers, valid for the
 *     duration of this call.
 *   - some rank has an active source (host TU has done the MPI_Allreduce gate).
 *   - rt_source_injection_initial_operations_preloop has already run for any
 *     gas-source self-emission case.
 * ========================================================================== */
void rt_source_injection_run_loop(const int *active_src,
                                   const struct RtSrcLocalIn *host_locals,
                                   int num_active,
                                   int any_active_sink)
{
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
    rt_source_injection_begin_touched_tracker();
    gizmo_exit_bad_stop_if_requested("rt_source_injection:touched_tracker");
#endif
    RtSrcInjectionSpec::Aux aux{};
    aux.host_locals     = host_locals;
    aux.host_active_src = active_src;

    /* Non-iterative engine handoff — mirrors thermal_fb_calc in
     * galaxy_sf/thermal_fb.cc. nlr_default_args() supplies P/CellP/num_total
     * and other defaults; we only override active_list, num_active, aux.
     * Subgroup / ghost_safety_factor / num_total wiring is for
     * neighbor_loop_args_iterative (radfb_rp pattern), not us. */
    neighbor_loop_args args = nlr_default_args();
    args.active_list = const_cast<int *>(active_src);
    args.num_active  = num_active;
    args.aux         = &aux;

#ifdef RT_SINK_ANGLEWEIGHT_PHOTON_INJECTION
    if (!any_active_sink) {
        run_neighbor_loop<RtSrcInjectionOnewaySpec>(args);
    } else run_neighbor_loop<RtSrcInjectionSpec>(args);
#else
    (void)any_active_sink;
    run_neighbor_loop<RtSrcInjectionSpec>(args);
#endif
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
    Kokkos::fence();
    const int n=*s_rt_n_touched_local_gas;
    if(n<0 || n>s_rt_touched_capacity) endrun(7733);
    gizmo_exit_bad_stop_if_requested("rt_source_injection:touched_publish");
    for(int q=0;q<n;q++) { const int i=s_rt_touched_local_gas[q]; if(i>=0 && i<N_gas && P[i].Mass>0) cbe_rad_publish_bridge(i,P,CellP); }
#endif
}

#endif /* RT_SOURCE_INJECTION */
