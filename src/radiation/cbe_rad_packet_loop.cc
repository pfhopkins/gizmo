#include <mpi.h>
#include <cstring>
#include <vector>
#include <Kokkos_Core.hpp>
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../mesh/kernel.h"
#include "cbe_rad_packet_loop.h"
#include "../sidm/cbe_integrator_functions.h"
#include "../mesh/ghost_writeback.h"
#include "../mesh/ghost_writeback_ops.h"

#ifdef CBE_INTEGRATOR_RAD_OWN_MESH
static CbeRadPacketScratch *s_packet_scratch=nullptr;
static int s_packet_capacity=0;

bool cbe_rad_packet_scratch_ensure(int n)
{
    if(n<=s_packet_capacity) return (s_packet_scratch!=nullptr);
    CbeRadPacketScratch *grown=(CbeRadPacketScratch*)gizmo_gpu_alloc_shared((size_t)n*sizeof(*grown),"cbe_rad_packet_scratch");
    if(!grown) {endrun(81218);return false;}
    memset(grown,0,(size_t)n*sizeof(*grown));
    if(s_packet_scratch) {
        memcpy(grown,s_packet_scratch,(size_t)s_packet_capacity*sizeof(*grown));
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(s_packet_scratch);
    }
    s_packet_scratch=grown;
    s_packet_capacity=n;
    return true;
}
CbeRadPacketScratch *cbe_rad_packet_scratch_host(void) {return s_packet_scratch;}
int cbe_rad_packet_scratch_capacity(void) {return s_packet_capacity;}
void cbe_rad_packet_scratch_free(void)
{
    if(s_packet_scratch) Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(s_packet_scratch);
    s_packet_scratch=nullptr;s_packet_capacity=0;
}
static void cbe_rad_scratch_pack(int i,char *dst){CbeRadPacketScratch z{};const CbeRadPacketScratch *s=cbe_rad_packet_scratch_host();memcpy(dst,(s&&i<cbe_rad_packet_scratch_capacity())?&s[i]:&z,sizeof(z));}
static void cbe_rad_scratch_unpack(int i,const char *src)
{
    CbeRadPacketScratch *s=cbe_rad_packet_scratch_host();if(s&&i<s_packet_capacity)memcpy(&s[i],src,sizeof(*s));
}
const struct ghost_compact_record *cbe_rad_scratch_record_ptr(void)
{
    static const struct ghost_compact_record rec={sizeof(CbeRadPacketScratch),cbe_rad_scratch_pack,cbe_rad_scratch_unpack};
    return &rec;
}

#ifdef RT_SOURCE_INJECTION
bool CbeRadSourceNormSpec::is_active(int i){return P[i].Type!=0&&((1<<P[i].Type)&RT_SOURCES)&&P[i].Mass>0&&P[i].KernelRadius>0&&P[i].TimeBin>=0;}
double CbeRadSourceNormSpec::search_radius(const neighbor_loop_args&,int,int i){return P[i].KernelRadius;}
void CbeRadSourceNormSpec::apply_active_writeback(const neighbor_loop_args&a,int,int i,const AccumData&o){a.P[i].KernelSum_Around_RT_Source=o.sum;}
void cbe_rad_source_packet_normalize(void){int *l=nullptr,n=0;if(!nlr_build_active_list(CbeRadSourceNormSpec::is_active,&l,&n,"cbe_rad_source_norm_active"))return;neighbor_loop_args a=nlr_default_args();a.active_list=l;a.num_active=n;run_neighbor_loop<CbeRadSourceNormSpec>(a);nlr_free_active_list(l);}
#endif

bool CbeRadAmbientGatherSpec::is_active(int i) {return CBE_INTEGRATOR_RAD_DOES_TYPE(P[i].Type)&&P[i].TimeBin>=0&&P[i].Mass>0&&P[i].AGS_KernelRadius>0;}
double CbeRadAmbientGatherSpec::search_radius(const neighbor_loop_args&,int,int i) {return P[i].AGS_KernelRadius;}
void CbeRadAmbientGatherSpec::populate_device_context(const neighbor_loop_args&a,DeviceContext&c) {c.scratch=static_cast<const Aux*>(a.aux)->scratch;}
void CbeRadAmbientGatherSpec::apply_active_writeback(const neighbor_loop_args&a,int,int i,const AccumData&o)
{
    CbeRadPacketScratch &s=static_cast<const Aux*>(a.aux)->scratch[i]; s.Z=o.Z;
    s.rho=(o.Z>0)?o.rho_num/o.Z:0; const double im=(o.rho_num>0)?1/o.rho_num:0;
    for(int k=0;k<3;k++) s.v_gas[k]=o.v_num[k]*im;
    s.T_gas=o.Tgas_num*im; s.T_dust=o.Tdust_num*im;
    for(int k=0;k<N_RT_FREQ_BINS;k++) {s.chi_a[k]=(o.Z>0)?o.chi_a_num[k]/o.Z:0;s.chi_s[k]=(o.Z>0)?o.chi_s_num[k]/o.Z:0;}
}

bool CbeRadGasReturnSpec::is_active(int i) {return CbeRadAmbientGatherSpec::is_active(i)&&s_packet_scratch&&i<s_packet_capacity&&(s_packet_scratch[i].return_energy!=0||s_packet_scratch[i].return_momentum[0]!=0||s_packet_scratch[i].return_momentum[1]!=0||s_packet_scratch[i].return_momentum[2]!=0);}
double CbeRadGasReturnSpec::search_radius(const neighbor_loop_args&,int,int i) {return P[i].AGS_KernelRadius;}

GHOST_WRITEBACK_BUNDLE_BEGIN(cbe_rad_gas_return)
    GHOST_WRITEBACK_GAS_ADD(CBE_Rad_ReturnEnergy)
    GHOST_WRITEBACK_GAS_ADD_VEC3(CBE_Rad_ReturnMomentum)
GHOST_WRITEBACK_BUNDLE_END(cbe_rad_gas_return)
void CbeRadGasReturnSpec::ghost_writeback_begin(const neighbor_loop_args&,const NeighborLoopPlan&) {ghost_writeback_begin_bundle(cbe_rad_gas_return_ghost_writeback_bundle_ptr());}
void CbeRadGasReturnSpec::ghost_writeback_end(const neighbor_loop_args&,const NeighborLoopPlan&) {ghost_writeback_end_bundle(cbe_rad_gas_return_ghost_writeback_bundle_ptr());}

void cbe_rad_packet_ambient_gather(void)
{
    const int scratch_needed=DMAX(All.MaxPart,NumPart+ghost_get_num_ghosts());
    cbe_rad_packet_scratch_ensure(scratch_needed>0?scratch_needed:1);
    gizmo_exit_bad_stop_if_requested("cbe_rad:ambient_scratch");
    if(!s_packet_scratch) return;
    for(int i:ActiveParticleList) if(i>=0&&i<NumPart&&P[i].TimeBin>=0&&TimeBinActive[P[i].TimeBin]&&CBE_INTEGRATOR_RAD_DOES_TYPE(P[i].Type)) {
        memset(&s_packet_scratch[i],0,sizeof(s_packet_scratch[i]));
    }
    int *list=nullptr,n=0;
    if(nlr_build_active_list(CbeRadAmbientGatherSpec::is_active,&list,&n,"cbe_rad_ambient_active")) {
        CbeRadAmbientGatherSpec::Aux aux{s_packet_scratch}; neighbor_loop_args args=nlr_default_args();args.active_list=list;args.num_active=n;args.aux=&aux;
        run_neighbor_loop<CbeRadAmbientGatherSpec>(args);nlr_free_active_list(list);
    }
}

void cbe_rad_packet_material_update_and_return(void)
{
    if(!s_packet_scratch) return;
    int have_return_local=0;
    for(int i:ActiveParticleList) if(i>=0&&i<NumPart&&CBE_INTEGRATOR_RAD_DOES_TYPE(P[i].Type)&&P[i].Mass>0) {
        CbeRadPacketScratch &s=s_packet_scratch[i]; const double dt=get_particle_timestep_in_physical(i,P); if(!(dt>0))continue;
        double donation[N_RT_FREQ_BINS]={0},donation_pred[N_RT_FREQ_BINS]={0};
        double Erad_before=0,M_before[3]={0};
        for(int kf=0;kf<N_RT_FREQ_BINS;kf++) for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) {
            Erad_before+=P[i].CBE_Rad_moments[kf][kb][0];
            for(int kd=0;kd<3;kd++) M_before[kd]+=P[i].CBE_Rad_moments[kf][kb][kd+1];
        }
        for(int kf=0;kf<N_RT_FREQ_BINS;kf++) {
            for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) {
                double row[9],row_pred[9];for(int km=0;km<9;km++){row[km]=P[i].CBE_Rad_moments[kf][kb][km];row_pred[km]=P[i].CBE_Rad_moments_pred[kf][kb][km];}
                double absorbed=0,absorbed_pred=0,dm[3]={0},dm_pred[3]={0};
                cbe_rad_material_row_operator(row,dt,s.chi_a[kf],s.chi_s[kf],s.v_gas,absorbed,dm);cbe_rad_repair_row(row);
                cbe_rad_material_row_operator(row_pred,dt,s.chi_a[kf],s.chi_s[kf],s.v_gas,absorbed_pred,dm_pred);cbe_rad_repair_row(row_pred);
                const int kt=rt_get_donation_target_bin(kf);if(kt>=0)donation[kt]+=absorbed;
                if(kt>=0)donation_pred[kt]+=absorbed_pred;
                for(int km=0;km<9;km++){P[i].CBE_Rad_moments[kf][kb][km]=row[km];P[i].CBE_Rad_moments_pred[kf][kb][km]=row_pred[km];}
            }
        }
        for(int kf=0;kf<N_RT_FREQ_BINS;kf++) if(donation[kf]>0||donation_pred[kf]>0) {
            double *row=P[i].CBE_Rad_moments[kf][0],*row_pred=P[i].CBE_Rad_moments_pred[kf][0];
            row[0]+=donation[kf];row[4]+=donation[kf]/3;row[5]+=donation[kf]/3;cbe_rad_repair_row(row);
            row_pred[0]+=donation_pred[kf];row_pred[4]+=donation_pred[kf]/3;row_pred[5]+=donation_pred[kf]/3;cbe_rad_repair_row(row_pred);
#ifdef RT_INFRARED
            if(kf==RT_FREQ_BIN_INFRARED) {P[i].CBE_Rad_IR_S[0]+=donation[kf]/DMAX(s.T_dust,MIN_REAL_NUMBER);P[i].CBE_Rad_IR_S_pred[0]+=donation_pred[kf]/DMAX(s.T_dust,MIN_REAL_NUMBER);}
#endif
        }
        double Erad_after=0,M_after[3]={0};
        for(int kf=0;kf<N_RT_FREQ_BINS;kf++) for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) {
            Erad_after+=P[i].CBE_Rad_moments[kf][kb][0];
            for(int kd=0;kd<3;kd++) M_after[kd]+=P[i].CBE_Rad_moments[kf][kb][kd+1];
        }
        const double dErad=Erad_after-Erad_before;double dM[3];for(int kd=0;kd<3;kd++)dM[kd]=M_after[kd]-M_before[kd];
        s.return_energy=-dErad/RT_SPEEDOFLIGHT_REDUCTION;
#if !defined(FREEZE_HYDRO) && !defined(RT_DISABLE_RAD_PRESSURE)
        for(int kd=0;kd<3;kd++)s.return_momentum[kd]=-All.cf_atime*dM[kd]/C_LIGHT_CODE_REDUCED;
#endif
        if(s.return_energy!=0||s.return_momentum[0]!=0||s.return_momentum[1]!=0||s.return_momentum[2]!=0) have_return_local=1;
    }
    int have_return=have_return_local;
    if(NTask>1) MPI_Allreduce(MPI_IN_PLACE,&have_return,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    if(!have_return) return;
    for(int i=0;i<N_gas;i++){CellP[i].CBE_Rad_ReturnEnergy=0;CellP[i].CBE_Rad_ReturnMomentum={};}
    int *list=nullptr,n=0;if(nlr_build_active_list(CbeRadGasReturnSpec::is_active,&list,&n,"cbe_rad_return_active")) {
        CbeRadGasReturnSpec::Aux aux{s_packet_scratch};neighbor_loop_args args=nlr_default_args();args.active_list=list;args.num_active=n;args.aux=&aux;run_neighbor_loop<CbeRadGasReturnSpec>(args);nlr_free_active_list(list);
    }
    for(int i=0;i<N_gas;i++) if(P[i].Type==0&&P[i].Mass>0&&
        (CellP[i].CBE_Rad_ReturnEnergy!=0||CellP[i].CBE_Rad_ReturnMomentum[0]!=0||
         CellP[i].CBE_Rad_ReturnMomentum[1]!=0||CellP[i].CBE_Rad_ReturnMomentum[2]!=0)) {
        const double dE=CellP[i].CBE_Rad_ReturnEnergy;const Vec3<double> dp=CellP[i].CBE_Rad_ReturnMomentum;
#if !defined(FREEZE_HYDRO) && !defined(RT_DISABLE_RAD_PRESSURE)
        const Vec3<double> v0=P[i].Vel;P[i].Vel+=dp/P[i].Mass;P[i].dp+=dp;CellP[i].VelPred+=dp/P[i].Mass;
        const double dK=0.5*P[i].Mass*(P[i].Vel.norm_sq()-v0.norm_sq())/(All.cf_atime*All.cf_atime);CellP[i].InternalEnergy=DMAX(All.MinEgySpec,CellP[i].InternalEnergy-dK/P[i].Mass);CellP[i].InternalEnergyPred=DMAX(All.MinEgySpec,CellP[i].InternalEnergyPred-dK/P[i].Mass);
#endif
        if(dE!=0){CellP[i].InternalEnergy+=dE/P[i].Mass;CellP[i].InternalEnergyPred+=dE/P[i].Mass;}
    }
}
#endif
