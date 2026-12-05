/* SUBCLOUD inside GIZMO: molecular clouds (linked sets of dense, molecular gas cells) among the gas of every FOF group,
   right after SUBFIND_HBT and SUBCLUSTER, written to groups_NNN/subcloud_tab_NNN.hdf5 with references into
   fof_subhalo_tab_NNN.hdf5 and links to the previous cloud catalogue on disk (subcloud_desc / subcloud_prog files).
   The whole pipeline is structure/subcloud/subcloud_run.h; this file maps GIZMO's data and parameters onto it.
   Runs on task 0 on the group members SUBFIND_HBT gathered there, in their global (group, type, key) order.
   Particle data are not changed. All choices are parameter-file entries Subcloud... (defaults in begrun.cc).
   Cell quantities: n_H = X_H rho / m_p with the chemistry's X_H = 1 / (1 + 4 ABHE); f_H2 = 2 x_H2 of SGCHEM (0 without
   SGCHEM: set SubcloudMinH2Fraction 0 then); T from u with gamma = 5/3 and the mean molecular weight of H, H2, H+ and
   neutral He (the chemistry's own temperature is not in snapshots); hydro kernel radius P[].KernelRadius.
   In a snapshot run (RestartFlag 3) the density and kernel radius are those read from the snapshot (kept in
   CellP[].SubcloudSnap... before init's density loop replaces them), so the selection is that of the output itself. */
#include <mpi.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <vector>
#include "../../declarations/allvars.h"
#include "../../core/proto.h"

#if defined(FOF) && defined(SUBFIND_HBT) && defined(SUBCLOUD)
#include "../../mesh/kernel.h"
#ifdef SGCHEM
#include "../../cooling/sgchem/sgchem_consts.h"
#endif
#include "../hbt/hbt_catalogue.h"
#include "../hbt/hbt_unbind_core.h"
#include "../hbt/hbt_kernel_gizmo.h"
#include "subcloud_run.h"
#include "subcloud_gizmo.h"

static long long SubcloudNselAll = -1;
static double SubcloudMselAll = -1;

static double subcloud_xh(void)
{
#ifdef SGCHEM
    return 1. / (1. + 4. * (ABHE));
#else
    return HYDROGEN_MASSFRAC;
#endif
}

static subcloud_params subcloud_gizmo_params(void)
{
    subcloud_params sp = subcloud_params_default(1. / UNIT_LENGTH_IN_PC, 1. / UNIT_MASS_IN_SOLAR);
    sp.min_nh = All.SubcloudMinDensityNH; sp.min_fh2 = All.SubcloudMinH2Fraction; sp.max_temp = All.SubcloudMaxTemperature;
    sp.link_mode = All.SubcloudLinkMode; sp.link_factor = All.SubcloudLinkFactor; sp.link_max = All.SubcloudLinkMaxPc / UNIT_LENGTH_IN_PC; sp.link_length = All.SubcloudLinkLengthPc / UNIT_LENGTH_IN_PC;
    sp.min_cells = All.SubcloudMinCells; sp.min_mass = All.SubcloudMinMassMsun / UNIT_MASS_IN_SOLAR; sp.whole_group = All.SubcloudSearchWholeGroup;
    sp.min_shared_fraction = All.SubcloudMinSharedFraction; sp.lineage = All.SubcloudLineage; sp.cluster_min_fraction = All.SubcloudClusterMinFraction;
    return sp;
}

/* n_H [cm^-3], H2 mass fraction of H, temperature [K], comoving hydro kernel radius of gas cell p */
static void subcloud_cell(int p, double *nh, double *fh2, double *temp, double *hsml)
{
    const double a3inv = All.ComovingIntegrationOn ? 1. / (All.Time * All.Time * All.Time) : 1.;
    const double rho = (RestartFlag == 3) ? CellP[p].SubcloudSnapDensity : CellP[p].Density;
    double xh2 = 0, xhp = 0, abhe = (1. / subcloud_xh() - 1.) / 4.;
#ifdef SGCHEM
    xh2 = CellP[p].TracAbund[IH2]; xhp = CellP[p].TracAbund[IHP];
#endif
    const double mu = (1. + 4. * abhe) / (1. + abhe - xh2 + xhp);
    *nh = subcloud_xh() * rho * a3inv * UNIT_DENSITY_IN_NHCGS;
    *fh2 = 2. * xh2;
    *temp = (2. / 3.) * CellP[p].InternalEnergyPred * UNIT_SPECEGY_IN_CGS * mu * PROTONMASS_CGS / BOLTZMANN_CGS;
    *hsml = (RestartFlag == 3) ? CellP[p].SubcloudSnapKernelRadius : P[p].KernelRadius;
}

void subcloud_fill_member(int p, hbt_member_t &m)
{
    m.CloudNH = m.CloudFH2 = m.CloudTemp = m.CloudHsml = m.CloudMetal = m.CloudU = m.CloudBirth = 0; m.CloudGen = (long long)P[p].ID_generation;
    if(P[p].Type == 0)
    {
        subcloud_cell(p, &m.CloudNH, &m.CloudFH2, &m.CloudTemp, &m.CloudHsml);
        m.CloudU = CellP[p].InternalEnergyPred;
#ifdef METALS
        m.CloudMetal = P[p].Metallicity[0];
#endif
    }
#ifdef GALSF
    if(P[p].Type == 4) {m.CloudBirth = P[p].FormationTime;}
#endif
}

void subcloud_count_selected(void)
{
    const subcloud_params sp = subcloud_gizmo_params();
    long long nloc = 0, mloc = 0, mall = 0; /* mass in integer units of 1e-6 Msun: the sum does not depend on the task count */
    for(int p = 0; p < NumPart; p++)
    {
        if(P[p].Type != 0) {continue;}
        double nh, fh2, temp, hsml; subcloud_cell(p, &nh, &fh2, &temp, &hsml);
        if(subcloud_selected(sp, nh, fh2, temp)) {nloc++; mloc += llround(P[p].Mass * UNIT_MASS_IN_SOLAR * 1.e6);}
    }
    MPI_Allreduce(&nloc, &SubcloudNselAll, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&mloc, &mall, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    SubcloudMselAll = (double)mall * 1.e-6 / UNIT_MASS_IN_SOLAR;
}

void subcloud_gizmo(int num, const hbt_unbind_params &up, const hbt_member_t *M, long long nm, const long long *msub, long long nsub,
                    const unsigned long long *sub_mbid, const unsigned long long *sub_mbchild, long long ngroups, const long long *gfirstsub)
{
    const double t0 = my_second();
    const subcloud_params sp = subcloud_gizmo_params();
    hbt_tree_params tp = hbt_tree_params_default(); tp.theta = SUBFIND_HBT_TREE_THETA;
    const hbt_gizmo_pair_potential phi{};
    /* gas cells and stars of the groups as flat arrays */
    size_t n = 0;
    for(long long i = 0; i < nm; i++) {if(M[i].Type == 0 || M[i].Type == 4) {n++;}}
    std::vector<int> type(n + 1); std::vector<hbt_key_t> key(n + 1); std::vector<long long> gen(n + 1), group(n + 1), sub(n + 1);
    std::vector<double> pos(3 * n + 3), vel(3 * n + 3), mass(n + 1), h(n + 1), u(n + 1), hsml(n + 1), nh(n + 1), fh2(n + 1), temp(n + 1), metal(n + 1), birth(n + 1);
    size_t j = 0;
    for(long long i = 0; i < nm; i++)
    {
        if(!(M[i].Type == 0 || M[i].Type == 4)) {continue;}
        type[j] = M[i].Type; key[j] = hbt_key_make((uint64_t)M[i].ID, (uint64_t)M[i].Child); gen[j] = M[i].CloudGen; group[j] = (long long)M[i].GrNr - 1; sub[j] = msub[i];
        for(int k = 0; k < 3; k++) {pos[3 * j + k] = M[i].Pos[k]; vel[3 * j + k] = M[i].Vel[k];}
        mass[j] = M[i].Mass; h[j] = M[i].H; u[j] = M[i].CloudU; hsml[j] = M[i].CloudHsml; nh[j] = M[i].CloudNH; fh2[j] = M[i].CloudFH2; temp[j] = M[i].CloudTemp; metal[j] = M[i].CloudMetal; birth[j] = M[i].CloudBirth;
        j++;
    }
    subcloud_input in;
    in.n = (long)n; in.type = type.data(); in.key = key.data(); in.gen = gen.data(); in.group = group.data(); in.sub = sub.data(); in.birth = birth.data();
    in.cells.q.pos = pos.data(); in.cells.q.vel = vel.data(); in.cells.q.mass = mass.data(); in.cells.q.h = h.data(); in.cells.q.utherm = u.data();
    in.cells.hsml = hsml.data(); in.cells.nh = nh.data(); in.cells.fh2 = fh2.data(); in.cells.temp = temp.data(); in.cells.metal = metal.data();
    in.nsub = nsub; in.ngroups = ngroups; in.sub_mbid = sub_mbid; in.sub_mbchild = sub_mbchild; in.group_firstsub = gfirstsub;
    in.time = All.Time; in.redshift = All.ComovingIntegrationOn ? 1. / All.Time - 1. : 0; in.boxsize = up.box; in.xh = subcloud_xh();
    in.nselected_all = SubcloudNselAll; in.mselected_all = SubcloudMselAll;
    subcloud_summary s;
    const int rc = subcloud_run(sp, up, tp, phi, in, All.OutputDir, num, s);
    if(s.log.size() > 0) {printf("SUBCLOUD: WARNING: %s", s.log.c_str());}
    if(rc != 0) {printf("SUBCLOUD: failed with code %d (1: a key occurs twice among the group members, 2: a file cannot be written, 3: inconsistent previous catalogue)\n", rc); endrun(1215);}
    const double ms = UNIT_MASS_IN_SOLAR;
    printf("SUBCLOUD: groups_%03d/subcloud_tab_%03d.hdf5: %lld clouds with %lld cells, %g Msun (smallest %g, largest %g; H2 %g Msun), %lld bound; selected cells: %lld (%g Msun) in groups, %lld (%g Msun) in the whole volume\n",
           num, num, s.nclouds, s.nmembers, s.mclouds * ms, s.mmin * ms, s.mmax * ms, s.mh2 * ms, s.nbound, s.nselected, s.mselected * ms, SubcloudNselAll, SubcloudMselAll * ms);
    printf("SUBCLOUD: search sets %lld (%lld below the minimum, %lld failed), linked sets %lld; stars inside clouds %lld, clusters inside %lld; previous catalogue %d with %lld clouds: %lld with a descendant, %lld current clouds with a progenitor, members linked by own key %lld / by ancestor %lld; %g s on task 0\n",
           s.nsets, s.nskipped, s.nfailed, s.nlinked, s.nstars, s.nclusters_in, s.prevnum, s.nprev, s.nwithdesc, s.nwithprog, s.nexact, s.nlineage, timediff(t0, my_second()));
}

#endif
