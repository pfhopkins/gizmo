#ifndef CBE_RAD_PACKET_LOOP_H
#define CBE_RAD_PACKET_LOOP_H

#include <Kokkos_Core.hpp>
#include "../declarations/allvars.h"
#include "../mesh/neighbor_loop_runner.h"
#include "../mesh/mode_b_local_walker.h"

#ifdef CBE_INTEGRATOR_RAD_OWN_MESH

#include "rt_functions.h"

/* Ephemeral, non-restart packet state.  It is allocated outside P[] for the
 * synchronous ambient/gradient/force/material span in accel.cc. */
struct CbeRadPacketScratch {
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
    float grad[N_RT_FREQ_BINS][CBE_INTEGRATOR_NBASIS][9][3];
#ifdef RT_INFRARED
    float grad_s[CBE_INTEGRATOR_NBASIS][3];
#endif
#endif
    double Z,rho,v_gas[3],T_gas,T_dust,chi_a[N_RT_FREQ_BINS],chi_s[N_RT_FREQ_BINS];
#ifdef RT_INFRARED
    double chi_ir_gas_abs;
#endif
    double return_energy,return_momentum[3];
    double exposure[N_RT_FREQ_BINS][4];
};

CbeRadPacketScratch *cbe_rad_packet_scratch_host(void);
int cbe_rad_packet_scratch_capacity(void);
bool cbe_rad_packet_scratch_ensure(int n);
void cbe_rad_packet_scratch_free(void);
const struct ghost_compact_record *cbe_rad_scratch_record_ptr(void);
void cbe_rad_packet_ambient_gather(void);
void cbe_rad_packet_material_update_and_return(void);
#ifdef RT_SOURCE_INJECTION
void cbe_rad_source_packet_normalize(void);

struct CbeRadSourceNormActive {Vec3<double> pos;double h_search,h;};
struct CbeRadSourceNormAccum {double sum;};
struct CbeRadSourceNormSpec {
    static constexpr const char *loop_name="cbe_rad_source_norm";static constexpr bool writeback_writes_only_own_particle=true;static constexpr ModeBEvalOMP modeb_eval_omp=ModeBEvalOMP::BitwiseReadonly;
    static constexpr int search_mode=MODE_B_SEARCH_ONEWAY;static constexpr unsigned int neighbor_type_mask=CBE_INTEGRATOR_RADIATION_PARTICLETYPES;static constexpr mode_b_radius_policy_t radius_policy=MODE_B_RADIUS_NONGAS_AGS;
    static constexpr WritePattern write_pattern=WritePattern::ActiveReduceOnly;static constexpr SidxCacheKind sidx_cache_kind=SidxCacheKind::None;static constexpr bool uses_ghost_writeback=false,uses_ghost_write_detector=false;
    using CallScalars=NlrCommonScalars;using ActiveData=CbeRadSourceNormActive;using AccumData=CbeRadSourceNormAccum;using NeighborData=particle_data*;using DeviceContext=NeighborLoopDeviceContextBase;using ScatterData=NoScatter;using IdentityFields=NoIdentity;using IterControl=NotIterative;struct Aux{};
    static bool is_active(int i);static double search_radius(const neighbor_loop_args&,int,int i);static CallScalars populate_call_scalars(const neighbor_loop_args&){return nlr_common_scalars_from_all();}
    static void apply_active_writeback(const neighbor_loop_args&,int,int,const AccumData&);
    KOKKOS_INLINE_FUNCTION static void zero_accum(AccumData&a){a.sum=0;}KOKKOS_INLINE_FUNCTION static ActiveData load_active(const DeviceContext&c,int,int i,double h,const CallScalars&){return {c.P[i].Pos,h,c.P[i].KernelRadius};}
    KOKKOS_INLINE_FUNCTION static NeighborData load_neighbor(const DeviceContext&c,int j,const IdentitySidecar&,const ActiveData&){return &c.P[j];}
    KOKKOS_INLINE_FUNCTION static void pair_kernel(const ActiveData&a,const NeighborData&pj,AccumData&o,NoScatter&,const CallScalars&){const volatile int rad=CBE_INTEGRATOR_RAD_DOES_TYPE(pj->Type);if(!rad||!(pj->Mass>0)||!(a.h>0))return;Vec3<double>d=a.pos-pj->Pos;nearest_xyz(d);const double r2=d.norm_sq();if(r2>0&&r2<a.h*a.h)o.sum+=1-r2/(a.h*a.h);}
    KOKKOS_INLINE_FUNCTION static void merge_accum(AccumData&a,const AccumData&b){a.sum+=b.sum;}
};
#endif

struct CbeRadAmbientAccum {
    double Z,rho_num,v_num[3],Tgas_num,Tdust_num;
    double chi_a_num[N_RT_FREQ_BINS],chi_s_num[N_RT_FREQ_BINS];
#ifdef RT_INFRARED
    double chi_ir_gas_abs_num;
#endif
};
struct CbeRadAmbientActive { Vec3<double> pos; double h_search,h; int index; };
struct CbeRadAmbientNeighbor { particle_data *P; gas_cell_data *CellP; int j; };
struct CbeRadAmbientContext : NeighborLoopDeviceContextBase { CbeRadPacketScratch *scratch; };

struct CbeRadAmbientGatherSpec {
    static constexpr const char *loop_name="cbe_rad_ambient_gather";
    static constexpr bool writeback_writes_only_own_particle=true;
    static constexpr ModeBEvalOMP modeb_eval_omp=ModeBEvalOMP::BitwiseReadonly;
    static constexpr int search_mode=MODE_B_SEARCH_ONEWAY;
    static constexpr unsigned int neighbor_type_mask=1u;
    static constexpr mode_b_radius_policy_t radius_policy=MODE_B_RADIUS_DEFAULT;
    static constexpr WritePattern write_pattern=WritePattern::ActiveReduceOnly;
    static constexpr SidxCacheKind sidx_cache_kind=SidxCacheKind::GasOnly;
    static constexpr bool uses_ghost_writeback=false,uses_ghost_write_detector=false;
    using CallScalars=NlrCommonScalars; using ActiveData=CbeRadAmbientActive;
    using AccumData=CbeRadAmbientAccum; using NeighborData=CbeRadAmbientNeighbor;
    using DeviceContext=CbeRadAmbientContext; using ScatterData=NoScatter;
    using IdentityFields=NoIdentity; using IterControl=NotIterative;
    struct Aux { CbeRadPacketScratch *scratch; };
    static bool is_active(int i);
    static double search_radius(const neighbor_loop_args&,int,int i);
    static CallScalars populate_call_scalars(const neighbor_loop_args&) {return nlr_common_scalars_from_all();}
    static void populate_device_context(const neighbor_loop_args&,DeviceContext&);
    static void apply_active_writeback(const neighbor_loop_args&,int,int,const AccumData&);
    KOKKOS_INLINE_FUNCTION static void zero_accum(AccumData &a) {for(size_t b=0;b<sizeof(a);b++) ((char*)&a)[b]=0;}
    KOKKOS_INLINE_FUNCTION static ActiveData load_active(const DeviceContext &c,int,int i,double h,const CallScalars&) {
        ActiveData a{}; a.pos=c.P[i].Pos; a.h_search=h; a.h=c.P[i].AGS_KernelRadius; a.index=i; return a;
    }
    KOKKOS_INLINE_FUNCTION static NeighborData load_neighbor(const DeviceContext &c,int j,const IdentitySidecar&,const ActiveData&) {return {c.P,c.CellP,j};}
    KOKKOS_INLINE_FUNCTION static void pair_kernel(const ActiveData&a,const NeighborData&n,AccumData&o,NoScatter&,const CallScalars&cs) {
        const int j=n.j; const volatile int type=n.P[j].Type;
        if(!n.CellP || type!=0 || !(n.P[j].Mass>0) || !(n.CellP[j].Density>0) || !(a.h>0)) return;
        Vec3<double> dp=a.pos-n.P[j].Pos; nearest_xyz(dp); const double r2=dp.norm_sq(); if(!(r2>0) || r2>=a.h*a.h) return;
        double hi,h3,h4; kernel_hinv(a.h,&hi,&h3,&h4); double W,dW; kernel_main(sqrt(r2)*hi,h3,h4,&W,&dW,0);
        const double V=n.P[j].Mass/n.CellP[j].Density,w=V*W,rho=n.CellP[j].Density*cs.cf_a3inv,mw=w*rho;
        o.Z+=w; o.rho_num+=mw;
        for(int k=0;k<3;k++) o.v_num[k]+=mw*n.CellP[j].VelPred[k]/cs.cf_atime;
        o.Tgas_num+=mw*n.CellP[j].temperature();
#ifdef RT_INFRARED
        o.Tdust_num+=mw*n.CellP[j].Dust_Temperature;
#else
        o.Tdust_num+=mw*n.CellP[j].temperature();
#endif
        for(int kf=0;kf<N_RT_FREQ_BINS;kf++) { const double fa=rt_absorb_frac_albedo(j,kf,n.P,n.CellP),chi=rho*n.CellP[j].Rad_Kappa[kf]; o.chi_a_num[kf]+=w*chi*fa; o.chi_s_num[kf]+=w*chi*(1-fa); }
#ifdef RT_INFRARED
        o.chi_ir_gas_abs_num+=w*rho*n.CellP[j].Rad_Kappa[RT_FREQ_BIN_INFRARED]
            *rt_absorb_frac_albedo(j,RT_FREQ_BIN_INFRARED,n.P,n.CellP)
            *cbe_rad_ir_gas_absorption_fraction(j,n.P,n.CellP);
#endif
    }
    KOKKOS_INLINE_FUNCTION static void merge_accum(AccumData&d,const AccumData&s) {
#ifdef RT_INFRARED
        d.chi_ir_gas_abs_num+=s.chi_ir_gas_abs_num;
#endif
        d.Z+=s.Z; d.rho_num+=s.rho_num; d.Tgas_num+=s.Tgas_num; d.Tdust_num+=s.Tdust_num;
        for(int k=0;k<3;k++) d.v_num[k]+=s.v_num[k];
        for(int k=0;k<N_RT_FREQ_BINS;k++) {d.chi_a_num[k]+=s.chi_a_num[k];d.chi_s_num[k]+=s.chi_s_num[k];}
    }
};

struct CbeRadReturnActive {
    Vec3<double> pos;
    double h_search,h,Z,dE,dp[3],exposure[N_RT_FREQ_BINS][4];
};
struct CbeRadReturnContext : CbeRadAmbientContext {
    int *touched;
    int num_local_gas;
};
struct CbeRadReturnNeighbor : CbeRadAmbientNeighbor {
    int *touched;
    int num_local_gas;
};
struct CbeRadReturnAccum { char unused[4]; };
struct CbeRadGasReturnSpec {
    static constexpr const char *loop_name="cbe_rad_gas_return";
    static constexpr ModeBEvalOMP modeb_eval_omp=ModeBEvalOMP::EpsilonAtomic;
    static constexpr int search_mode=MODE_B_SEARCH_ONEWAY; static constexpr unsigned int neighbor_type_mask=1u;
    static constexpr mode_b_radius_policy_t radius_policy=MODE_B_RADIUS_DEFAULT;
    static constexpr WritePattern write_pattern=WritePattern::ActiveReduceOnly; static constexpr SidxCacheKind sidx_cache_kind=SidxCacheKind::GasOnly;
    static constexpr bool uses_ghost_writeback=true,uses_ghost_write_detector=false,keeps_neighbour_mass_positive=true,writes_neighbour_motion=false;
    using CallScalars=NlrCommonScalars; using ActiveData=CbeRadReturnActive; using AccumData=CbeRadReturnAccum;
    using NeighborData=CbeRadReturnNeighbor; using DeviceContext=CbeRadReturnContext;
    using ScatterData=NoScatter; using IdentityFields=NoIdentity; using IterControl=NotIterative;
    struct Aux { CbeRadPacketScratch *scratch; int *touched; };
    static bool is_active(int i); static double search_radius(const neighbor_loop_args&,int,int i);
    static CallScalars populate_call_scalars(const neighbor_loop_args&) {return nlr_common_scalars_from_all();}
    static void populate_device_context(const neighbor_loop_args&,DeviceContext&);
    static void apply_active_writeback(const neighbor_loop_args&,int,int,const AccumData&) {}
    static void ghost_writeback_begin(const neighbor_loop_args&,const NeighborLoopPlan&);
    static void ghost_writeback_end(const neighbor_loop_args&,const NeighborLoopPlan&);
    KOKKOS_INLINE_FUNCTION static void zero_accum(AccumData&) {}
    KOKKOS_INLINE_FUNCTION static ActiveData load_active(const DeviceContext&c,int,int i,double h,const CallScalars&) {
        const auto &s=c.scratch[i];
        ActiveData a{};
        a.pos=c.P[i].Pos; a.h_search=h; a.h=c.P[i].AGS_KernelRadius; a.Z=s.Z; a.dE=s.return_energy;
        for(int k=0;k<3;k++) a.dp[k]=s.return_momentum[k];
        for(int kf=0;kf<N_RT_FREQ_BINS;kf++) for(int k=0;k<4;k++) a.exposure[kf][k]=s.exposure[kf][k];
        return a;
    }
    KOKKOS_INLINE_FUNCTION static NeighborData load_neighbor(const DeviceContext&c,int j,const IdentitySidecar&,const ActiveData&) {
        return {{c.P,c.CellP,j},c.touched,c.num_local_gas};
    }
    KOKKOS_INLINE_FUNCTION static void pair_kernel(const ActiveData&a,const NeighborData&n,AccumData&,NoScatter&,const CallScalars&) {
        const int j=n.j;
        const volatile int type=n.P[j].Type;
        if(!n.CellP || type!=0 || !(n.P[j].Mass>0) || !(n.CellP[j].Density>0) || !(a.Z>0)) return;
        Vec3<double> dx=a.pos-n.P[j].Pos; nearest_xyz(dx);
        const double r2=dx.norm_sq();
        if(!(r2>0) || r2>=a.h*a.h) return;
        double hi,h3,h4,W,dW;
        kernel_hinv(a.h,&hi,&h3,&h4);
        kernel_main(sqrt(r2)*hi,h3,h4,&W,&dW,0);
        const double b=(n.P[j].Mass/n.CellP[j].Density)*W/a.Z;
        if(!(b>0)) return;
        auto &gas=n.CellP[j];
        Kokkos::atomic_add(&gas.CBE_Rad_ReturnEnergy,b*a.dE);
        for(int k=0;k<3;k++) Kokkos::atomic_add(&gas.CBE_Rad_ReturnMomentum[k],b*a.dp[k]);
        for(int kf=0;kf<N_RT_FREQ_BINS;kf++) for(int k=0;k<4;k++)
            Kokkos::atomic_add(&gas.CBE_Rad_PacketExposure[kf][k],b*a.exposure[kf][k]);
        if(!Kokkos::atomic_exchange(&gas.CBE_Rad_ReturnTouched,1) && j<n.num_local_gas) {
            const int slot=Kokkos::atomic_fetch_add(n.touched,1);
            n.touched[slot+1]=j;
        }
    }
    KOKKOS_INLINE_FUNCTION static void merge_accum(AccumData&,const AccumData&) {}
};

#endif
#endif
