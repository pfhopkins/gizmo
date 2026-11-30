/* C++ implementation: Ulrich Steinwandel (uli@mpa-garching.mpg.de).
   Based on the SGChem Fortran networks by Simon Glover (GNU GPL, as distributed in Arepo). */
// chem_gizmo_backend.cc -- start-up of the C++ chemistry in GIZMO (host): the tables and the init-time cell template,
// built once in memory the device reads (SGChemDeviceData), handed to the cooling kernel. The per-cell calls are in
// cooling/sgchem/sgchem_functions.h.

#include "../../../declarations/allvars.h"

#if defined(SGCHEM)

#include "../../../core/proto.h"
#include "../../cooling.h"
#include "../../../gravity/gravtree_treecol_pixels.h"
#ifdef COSMIC_RAY_FLUID
#include "../../../eos/cosmic_ray_fluid/cosmic_ray_functions.h"
#endif
#include "../sgchem_functions.h"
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

void* chem_table_alloc(size_t bytes) { return gizmo_gpu_alloc_shared(bytes, "sgchem_tables"); }
void  chem_table_free(void* p) { gizmo_gpu_free_shared(p); }

static struct SGChemDeviceData *g_sg = nullptr;   // shared memory: host and device read it
const struct SGChemDeviceData *sgchem_device_data(void) { return g_sg; }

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
    if (!dd || !*dd || chem_cxx_tables_init(cfg, dd)) { int c = 3; sgchem_fatal_(&c); return; } // the stop request returns: no table use after it
#if CHEMISTRYNETWORK == 18
    if (n18_tables_load(dd)) { int c = 3; sgchem_fatal_(&c); return; }
#endif
    g_sg = (struct SGChemDeviceData*) gizmo_gpu_alloc_shared(sizeof(struct SGChemDeviceData), "sgchem_device_data");
    if (!g_sg) { int c = 3; sgchem_fatal_(&c); return; }
    std::memset((void*)g_sg, 0, sizeof(struct SGChemDeviceData));
    g_sg->tab = chem_cxx_tables();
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
