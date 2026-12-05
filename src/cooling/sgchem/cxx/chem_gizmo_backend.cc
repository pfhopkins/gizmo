/* C++ implementation: Ulrich Steinwandel (uli@mpa-garching.mpg.de).
   Based on the SGChem Fortran networks by Simon Glover (GNU GPL, as distributed in Arepo). */
// chem_gizmo_backend.cc -- start-up of the C++ chemistry in GIZMO (host): the tables and the init-time cell template,
// built once in memory the device reads (SGChemDeviceData), handed to the cooling kernel. The per-cell calls are in
// cooling/sgchem/sgchem_functions.h.

#include <mpi.h>
#ifndef MPI_UNDEFINED
#define MPI_UNDEFINED (-32766)
extern "C" int MPI_Comm_split(MPI_Comm comm, int color, int key, MPI_Comm *newcomm);
#endif
#include <Kokkos_Core.hpp>
#include "../../../declarations/gpu_all_mirror.h"
#include "../../../declarations/allvars.h"

#if defined(SGCHEM)

#include "../../../core/proto.h"
#include "../../../system/gpu_particles_arena.h"
#include "../../cooling.h"
#include "../../../gravity/gravtree_treecol_pixels.h"
#ifdef COSMIC_RAY_FLUID
#include "../../../eos/cosmic_ray_fluid/cosmic_ray_functions.h"
#endif
#include "../sgchem_functions.h"
#include <cstddef>
#include <cstring>

extern "C" void sgchem_fatal_(int* code);
void sgchem_set_device_data(const struct SGChemDeviceData *sg);   /* cooling.cc: the copy the cooling kernel reads */

#if CHEMISTRYNETWORK != 3 && CHEMISTRYNETWORK != 5 && CHEMISTRYNETWORK != 15 && CHEMISTRYNETWORK != 16 && CHEMISTRYNETWORK != 17 && CHEMISTRYNETWORK != 18 && CHEMISTRYNETWORK != 20
#error "SGCHEM supports CHEMISTRYNETWORK 3, 5, 15, 16, 17, 18 and 20."
#endif

#if defined(RT_TREECOL_DUST_WEIGHTED) || defined(RT_TREECOL_H2_CO)
static_assert(NPIX == CHEM_NPIX, "ChemCell pixel arrays are sized by NPIX");
#endif
static_assert(28 <= CHEM_NRATES && NRATES_CHEM <= CHEM_NRATES_CHEM_MAX, "rate array sizes");

namespace {

static constexpr size_t SGCHEM_SHM_ALIGN_DOUBLES = 8;   /* 64-byte alignment per table array */
static constexpr int    SGCHEM_NUM_TABLE_PTRS    = 76;

static MPI_Win sgchem_win        = MPI_WIN_NULL;
static double* sgchem_shm_base   = nullptr;
static size_t  sgchem_shm_cap    = 0;
static size_t  sgchem_shm_cursor = 0;
static int     sgchem_shm_active = 0;
static double* sgchem_dev_copy   = nullptr;

struct SGChemTablesWireMeta {
    ptrdiff_t off[SGCHEM_NUM_TABLE_PTRS];
    double dtlog, tmin, tmax;
};

static inline void sgchem_extract_offsets(const ChemTables& T, const double* base, SGChemTablesWireMeta& m)
{
    auto o = [base](const void* p) -> ptrdiff_t {
        return p ? (static_cast<const double*>(p) - base) : -1;
    };
    int k = 0;
    m.off[k++] = o(T.temptab);
    m.off[k++] = o(T.chtab);     m.off[k++] = o(T.dtchtab);
    m.off[k++] = o(T.cltab);     m.off[k++] = o(T.dtcltab);
    m.off[k++] = o(T.crtab);     m.off[k++] = o(T.crphot);
    m.off[k++] = o(T.phtab);     m.off[k++] = o(T.cst);
    m.off[k++] = o(T.co_temptab);    m.off[k++] = o(T.co_colntab);
    m.off[k++] = o(T.co_L0);         m.off[k++] = o(T.dTco_L0);
    m.off[k++] = o(T.co_lte);        m.off[k++] = o(T.co_n05);        m.off[k++] = o(T.co_alp);
    m.off[k++] = o(T.dTco_lte);      m.off[k++] = o(T.dTco_n05);      m.off[k++] = o(T.dTco_alp);
    m.off[k++] = o(T.co_vib_temptab); m.off[k++] = o(T.co_vib_colntab);
    m.off[k++] = o(T.co_vib_LTE_final); m.off[k++] = o(T.dTco_vib_LTE);
    m.off[k++] = o(T.h2o_temptab);   m.off[k++] = o(T.h2o_colntab);
    m.off[k++] = o(T.h2o_L0_ortho);  m.off[k++] = o(T.dTh2o_L0_ortho);
    m.off[k++] = o(T.h2o_L0_para);   m.off[k++] = o(T.dTh2o_L0_para);
    m.off[k++] = o(T.h2o_LTE_ortho); m.off[k++] = o(T.dTh2o_LTE_ortho);
    m.off[k++] = o(T.h2o_n05_ortho); m.off[k++] = o(T.dTh2o_n05_ortho);
    m.off[k++] = o(T.h2o_alp_ortho); m.off[k++] = o(T.dTh2o_alp_ortho);
    m.off[k++] = o(T.h2o_LTE_para);  m.off[k++] = o(T.dTh2o_LTE_para);
    m.off[k++] = o(T.h2o_n05_para);  m.off[k++] = o(T.dTh2o_n05_para);
    m.off[k++] = o(T.h2o_alp_para);  m.off[k++] = o(T.dTh2o_alp_para);
    m.off[k++] = o(T.h2o_vib_temptab); m.off[k++] = o(T.h2o_vib_colntab);
    m.off[k++] = o(T.h2o_vib_LTE_final); m.off[k++] = o(T.dTh2o_vib_LTE);
    m.off[k++] = o(T.h2_opac_temp);  m.off[k++] = o(T.h2_opac_column); m.off[k++] = o(T.h2_opac);
    m.off[k++] = o(T.wss_C);  m.off[k++] = o(T.wss_N);  m.off[k++] = o(T.wss_O);
    m.off[k++] = o(T.wss_Ne); m.off[k++] = o(T.wss_Mg); m.off[k++] = o(T.wss_Si);
    m.off[k++] = o(T.wss_S);  m.off[k++] = o(T.wss_Ca); m.off[k++] = o(T.wss_Fe);
    m.off[k++] = o(T.HeI_tbl);       m.off[k++] = o(T.HeII_tbl);
    m.off[k++] = o(T.CO_self_shielding); m.off[k++] = o(T.CO_H2_shielding);
    m.off[k++] = o(T.chi_tab_mathis); m.off[k++] = o(T.chi_tab_black);
    m.off[k++] = o(T.temp_table);    m.off[k++] = o(T.gamma_table);   m.off[k++] = o(T.eh2_table);
    m.off[k++] = o(T.hng);
    m.off[k++] = o(T.h2_rv_heat);
    m.off[k++] = o(T.vis_co_columns); m.off[k++] = o(T.vis_h2_columns); m.off[k++] = o(T.vis_co_factors);
    m.off[k++] = o(T.n20_cie_log10T); m.off[k++] = o(T.n20_cie_log10_lam_he); m.off[k++] = o(T.n20_cie_log10_lam_met);
    m.off[k++] = o(T.n20_cie_xe_he);  m.off[k++] = o(T.n20_cie_xe_met);
    while (k < SGCHEM_NUM_TABLE_PTRS) m.off[k++] = -1;
    m.dtlog = T.dtlog; m.tmin = T.tmin; m.tmax = T.tmax;
}

static inline ChemTables sgchem_bind_offsets(const double* base, const SGChemTablesWireMeta& m)
{
    auto p = [base](ptrdiff_t off) -> const double* {
        return (off >= 0) ? (base + off) : nullptr;
    };
    ChemTables T;
    std::memset(&T, 0, sizeof(T));
    int k = 0;
    T.temptab = p(m.off[k++]);
    T.chtab   = reinterpret_cast<const double (*)[CHEM_NCHTAB]>(p(m.off[k++]));
    T.dtchtab = reinterpret_cast<const double (*)[CHEM_NCHTAB]>(p(m.off[k++]));
    T.cltab   = reinterpret_cast<const double (*)[CHEM_NCLTAB]>(p(m.off[k++]));
    T.dtcltab = reinterpret_cast<const double (*)[CHEM_NCLTAB]>(p(m.off[k++]));
    T.crtab   = p(m.off[k++]); T.crphot = p(m.off[k++]);
    T.phtab   = p(m.off[k++]); T.cst    = p(m.off[k++]);
    T.co_temptab = p(m.off[k++]);    T.co_colntab = p(m.off[k++]);
    T.co_L0      = p(m.off[k++]);    T.dTco_L0    = p(m.off[k++]);
    T.co_lte     = p(m.off[k++]);    T.co_n05     = p(m.off[k++]);    T.co_alp    = p(m.off[k++]);
    T.dTco_lte   = p(m.off[k++]);    T.dTco_n05   = p(m.off[k++]);    T.dTco_alp  = p(m.off[k++]);
    T.co_vib_temptab   = p(m.off[k++]); T.co_vib_colntab = p(m.off[k++]);
    T.co_vib_LTE_final = p(m.off[k++]); T.dTco_vib_LTE   = p(m.off[k++]);
    T.h2o_temptab   = p(m.off[k++]); T.h2o_colntab    = p(m.off[k++]);
    T.h2o_L0_ortho  = p(m.off[k++]); T.dTh2o_L0_ortho = p(m.off[k++]);
    T.h2o_L0_para   = p(m.off[k++]); T.dTh2o_L0_para  = p(m.off[k++]);
    T.h2o_LTE_ortho = p(m.off[k++]); T.dTh2o_LTE_ortho = p(m.off[k++]);
    T.h2o_n05_ortho = p(m.off[k++]); T.dTh2o_n05_ortho = p(m.off[k++]);
    T.h2o_alp_ortho = p(m.off[k++]); T.dTh2o_alp_ortho = p(m.off[k++]);
    T.h2o_LTE_para  = p(m.off[k++]); T.dTh2o_LTE_para  = p(m.off[k++]);
    T.h2o_n05_para  = p(m.off[k++]); T.dTh2o_n05_para  = p(m.off[k++]);
    T.h2o_alp_para  = p(m.off[k++]); T.dTh2o_alp_para  = p(m.off[k++]);
    T.h2o_vib_temptab   = p(m.off[k++]); T.h2o_vib_colntab = p(m.off[k++]);
    T.h2o_vib_LTE_final = p(m.off[k++]); T.dTh2o_vib_LTE   = p(m.off[k++]);
    T.h2_opac_temp   = p(m.off[k++]); T.h2_opac_column = p(m.off[k++]); T.h2_opac = p(m.off[k++]);
    T.wss_C  = p(m.off[k++]); T.wss_N  = p(m.off[k++]); T.wss_O  = p(m.off[k++]);
    T.wss_Ne = p(m.off[k++]); T.wss_Mg = p(m.off[k++]); T.wss_Si = p(m.off[k++]);
    T.wss_S  = p(m.off[k++]); T.wss_Ca = p(m.off[k++]); T.wss_Fe = p(m.off[k++]);
    T.HeI_tbl  = p(m.off[k++]); T.HeII_tbl = p(m.off[k++]);
    T.CO_self_shielding = p(m.off[k++]); T.CO_H2_shielding = p(m.off[k++]);
    T.chi_tab_mathis    = p(m.off[k++]); T.chi_tab_black   = p(m.off[k++]);
    T.temp_table  = p(m.off[k++]); T.gamma_table = p(m.off[k++]); T.eh2_table = p(m.off[k++]);
    T.hng         = p(m.off[k++]);
    T.h2_rv_heat  = p(m.off[k++]);
    T.vis_co_columns = p(m.off[k++]); T.vis_h2_columns = p(m.off[k++]); T.vis_co_factors = p(m.off[k++]);
    T.n20_cie_log10T = p(m.off[k++]); T.n20_cie_log10_lam_he = p(m.off[k++]); T.n20_cie_log10_lam_met = p(m.off[k++]);
    T.n20_cie_xe_he  = p(m.off[k++]); T.n20_cie_xe_met  = p(m.off[k++]);
    T.dtlog = m.dtlog; T.tmin = m.tmin; T.tmax = m.tmax;
    return T;
}

} /* anonymous namespace */

void* chem_table_alloc(size_t bytes)
{
    if (sgchem_shm_active) {
        size_t nd = (bytes + sizeof(double) - 1) / sizeof(double);
        size_t aligned = ((nd + SGCHEM_SHM_ALIGN_DOUBLES - 1) / SGCHEM_SHM_ALIGN_DOUBLES) * SGCHEM_SHM_ALIGN_DOUBLES;
        if (sgchem_shm_cursor + aligned > sgchem_shm_cap) return nullptr;
        double* p = sgchem_shm_base + sgchem_shm_cursor;
        sgchem_shm_cursor += aligned;
        return p;
    }
    return gizmo_gpu_alloc_shared(bytes, "sgchem_tables");
}

void chem_table_free(void* p)
{
    if (sgchem_shm_base && p >= (void*)sgchem_shm_base && p < (void*)(sgchem_shm_base + sgchem_shm_cap)) return;
    gizmo_gpu_free_shared(p);
}

static struct SGChemDeviceData *g_sg = nullptr;   // shared memory: host and device read it
const struct SGChemDeviceData *sgchem_device_data(void) { return g_sg; }
const double *sgchem_shared_window_base(void) { return sgchem_shm_base; }
const double *sgchem_device_table_base(void) { return sgchem_dev_copy; }

void sgchem_tables_free(void)
{
    sgchem_set_device_data(nullptr);
    chem_cxx_tables_shutdown();
    if (sgchem_dev_copy) { gizmo_gpu_free_device(sgchem_dev_copy); sgchem_dev_copy = nullptr; }
    if (g_sg) { gizmo_gpu_free_shared(g_sg); g_sg = nullptr; }
    if (sgchem_win != MPI_WIN_NULL) { MPI_Win_free(&sgchem_win); sgchem_win = MPI_WIN_NULL; }
    sgchem_shm_base = nullptr;
    sgchem_shm_cap = 0;
    sgchem_shm_cursor = 0;
    sgchem_shm_active = 0;
}

void chem_cxx_tables_init(const struct ChemInitParams* p)
{
    ChemBuildConfig cfg;
    cfg.net = CHEMISTRYNETWORK;
    cfg.iflag_atom = p->iflag_atom; cfg.iflag_mn = p->iflag_mn; cfg.iflag_ad = p->iflag_ad;
    cfg.iflag_3bh2a = p->iflag_3bh2a; cfg.iflag_3bh2b = p->iflag_3bh2b; cfg.iflag_h3pra = p->iflag_h3pra;
#ifdef WSS_CIE_COOL
    cfg.wss_cie = 1;
#else
    cfg.wss_cie = 0;
#endif
    cfg.deff = p->deff; cfg.phi_pah = p->phi_pah;
    cfg.dust_to_gas_ratio = p->dust_to_gas_ratio;
    cfg.cosmic_ray_ion_rate = p->cosmic_ray_ion_rate;
    cfg.abhe = chem_cxx_abhe_default();
    const char* dd = p->tables_dir; // SGChemTablesPath (GIZMO) or the driver's argument; no environment fallback

    int mpi_init = 0;
    MPI_Initialized(&mpi_init);
    ChemTables dev_tab = {};
    if (!mpi_init) {
        if (!dd || !*dd || chem_cxx_tables_init(cfg, dd)) { int c = 3; sgchem_fatal_(&c); return; }
        dev_tab = chem_cxx_tables();
    } else {
        gizmo_node_comm_init();
        const size_t total_doubles = chem_tables_total_aligned_doubles(SGCHEM_SHM_ALIGN_DOUBLES);
        MPI_Aint segsize = (GizmoNodeRankOfTask == 0) ? (MPI_Aint)(total_doubles * sizeof(double)) : 0;
        MPI_Info win_info = MPI_INFO_NULL;
        MPI_Info_create(&win_info);
        MPI_Info_set(win_info, "alloc_shared_noncontig", "false");
        MPI_Info_set(win_info, "mpi_assert_memory_alloc_kinds", "system");
        double* seg = nullptr;
        MPI_Win_allocate_shared(segsize, sizeof(double), win_info, GizmoNodeComm, &seg, &sgchem_win);
        MPI_Info_free(&win_info);
        {
            MPI_Aint sz = 0; int du = 0;
            MPI_Win_shared_query(sgchem_win, 0, &sz, &du, &seg);
        }
        sgchem_shm_base   = seg;
        sgchem_shm_cap    = total_doubles;
        sgchem_shm_cursor = 0;

        MPI_Win_lock_all(0, sgchem_win);
        SGChemTablesWireMeta meta;
        std::memset(&meta, 0, sizeof(meta));
        int err = 0;
        if (ThisTask == 0) {
            sgchem_shm_active = 1;
            try {
                if (!dd || !*dd || chem_cxx_tables_init(cfg, dd)) err = 1;
            } catch (const std::bad_alloc&) {
                err = 1;
            }
            sgchem_shm_active = 0;
            if (!err) sgchem_extract_offsets(chem_cxx_tables(), sgchem_shm_base, meta);
        }
        MPI_Bcast(&err, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (err) {
            MPI_Win_unlock_all(sgchem_win);
            int c = 3; sgchem_fatal_(&c); return;
        }
        MPI_Bcast(&meta, (int)sizeof(meta), MPI_BYTE, 0, MPI_COMM_WORLD);
        if (GizmoNodeCount > 1) {
            MPI_Comm leaders = MPI_COMM_NULL;
            MPI_Comm_split(MPI_COMM_WORLD, (GizmoNodeRankOfTask == 0) ? 0 : MPI_UNDEFINED, ThisTask, &leaders);
            if (leaders != MPI_COMM_NULL) {
                const size_t chunk = 4U * 1024U * 1024U;   /* 32 MB chunks (< INT_MAX and mock/fabric caps) */
                for (size_t off = 0; off < total_doubles; off += chunk) {
                    const size_t cnt = (total_doubles - off < chunk) ? (total_doubles - off) : chunk;
                    MPI_Bcast(sgchem_shm_base + off, (int)cnt, MPI_DOUBLE, 0, leaders);
                }
                MPI_Comm_free(&leaders);
            }
        }
        MPI_Win_sync(sgchem_win);
        MPI_Barrier(GizmoNodeComm);
        MPI_Win_sync(sgchem_win);
        MPI_Win_unlock_all(sgchem_win);

        if (ThisTask != 0) {
            ChemTables host_tab = sgchem_bind_offsets(sgchem_shm_base, meta);
            chem_cxx_tables_bind(host_tab);
        }
        const bool host_accessible_on_dev =
            Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, Kokkos::HostSpace>::accessible ||
            (gizmo_gpu_memory_is_host_coherent() != 0);
        if (host_accessible_on_dev) {
            dev_tab = chem_cxx_tables();
        } else {
            const size_t total_bytes = total_doubles * sizeof(double);
            sgchem_dev_copy = (double*) gizmo_gpu_alloc_device(total_bytes, "sgchem_tables_dev");
            if (!sgchem_dev_copy) { int c = 3; sgchem_fatal_(&c); return; }
            gizmo_gpu_copy_to_device(sgchem_dev_copy, sgchem_shm_base, total_bytes);
            Kokkos::fence();
            dev_tab = sgchem_bind_offsets(sgchem_dev_copy, meta);
            if (ThisTask == 0) {
                std::printf("SGCHEM: node-shared host window %.1f MB/node + device copy %.1f MB/rank\n",
                            total_bytes / 1e6, total_bytes / 1e6);
            }
        }
    }
#if CHEMISTRYNETWORK == 18
    if (n18_tables_load(dd)) { int c = 3; sgchem_fatal_(&c); return; }
#endif
    g_sg = (struct SGChemDeviceData*) gizmo_gpu_alloc_shared(sizeof(struct SGChemDeviceData), "sgchem_device_data");
    if (!g_sg) { int c = 3; sgchem_fatal_(&c); return; }
    std::memset((void*)g_sg, 0, sizeof(struct SGChemDeviceData));
    g_sg->tab = dev_tab;
#if defined(RADTRANSFER) && defined(RT_CHEM_PHOTOION)
    g_sg->rt_r_h2 = sgchem_rt_h2_ratio();   /* sgchem_rt_init ran before the tables */
#endif
#ifdef SGCHEM_HMINUS_PHOTODETACHMENT_FROM_STELLAR_BANDS
    sgchem_hminus_band_means(g_sg->hm_band_mean);
#endif

    // init-time constants; per-cell fields are overwritten in chem_cxx_begin_cell
    ChemCell& c = g_sg->tmpl;
    chem_cxx_cell_defaults(c, g_sg->tab, CHEMISTRYNETWORK);   // c.tab = &g_sg->tab
    c.abhe = chem_cxx_abhe_default();
    c.iphoto = p->iphoto; c.isrf_option = p->isrf_option;
    c.iflag_mn = p->iflag_mn; c.iflag_ad = p->iflag_ad; c.iflag_atom = p->iflag_atom;
    c.iflag_3bh2a = p->iflag_3bh2a; c.iflag_3bh2b = p->iflag_3bh2b;
    c.iflag_h3pra = p->iflag_h3pra; c.iflag_h2opc = 0;
    c.deff = p->deff; c.phi_pah = p->phi_pah;
    c.h2_form_ex = p->h2_form_ex; c.h2_form_kin = p->h2_form_kin;
    c.f_rsc = 1.0; c.AV_conversion_factor = p->AV_conversion_factor; c.AV_ext = p->AV_ext;  // f_rsc as photoinit
    c.abundN = 0.0; c.G0_dust = 0.0; c.cr_energy_density = p->cr_energy_density;
#ifdef WSS_CIE_COOL
    for (int k = 0; k < 12; k++) c.Zmass[k] = 0.0;
#endif
#if defined(RT_TREECOL_DUST_WEIGHTED) || defined(RT_TREECOL_H2_CO)
    c.npix = NPIX;
    for (int k = 0; k < NPIX; k++) c.fac_uv[k] = 1.0 / NPIX;
#else
    c.npix = 0;
#endif
    sgchem_set_device_data(g_sg);
}

#endif /* SGCHEM */
