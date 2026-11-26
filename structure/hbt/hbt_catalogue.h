#ifndef HBT_CATALOGUE_H
#define HBT_CATALOGUE_H
/* Keyed GADGET-4-format group catalogue (FOF_WRITE_KEYED_CATALOGUE): groups_NNN/fof_subhalo_tab_NNN.hdf5 with
   GADGET-4 dataset names and per-type member key lists in place of a group-ordered snapshot. */
#if defined(FOF) && defined(FOF_WRITE_KEYED_CATALOGUE)
#include "../fof.h"

struct hbt_member_t
{
    int GrNr; int Type; MyIDType ID; MyIDType Child; double Mass, Pos[3], Vel[3];
#ifdef SUBFIND_HBT
    double H, U; /* gravitational kernel radius; thermal energy per unit mass (gas, else 0) */
#endif
#ifdef SUBCLUSTER
    double Age, Metal; /* stellar age in Gyr (stars, else 0); total metal mass fraction */
    unsigned long long Chain; /* KETJU chain of a star (0: none); SUBCLUSTER treats chain members as unsoftened */
#endif
#ifdef SUBCLOUD
    double CloudNH, CloudFH2, CloudTemp, CloudHsml, CloudMetal, CloudU, CloudBirth; /* gas: n_H [cm^-3], H2 mass fraction of H, T [K], hydro kernel radius, metal mass fraction, specific internal energy (independent of SUBFIND_HBT_NO_THERMAL_ENERGY); stars: formation time */
    long long CloudGen; /* ID generation number */
#endif
};

/* Grp: this task's groups, sorted by GrNr and contiguous in GrNr across tasks; mem: this task's group members */
void hbt_write_keyed_catalogue(int num, group_properties *Grp, int ngroups, hbt_member_t *mem, long nmem);
#ifdef SUBFIND_HBT
/* SUBFIND_HBT: subhaloes of all groups and the whole catalogue (groups, subhaloes, member keys in subhalo order); collective */
void hbt_subfind(int num, group_properties *Grp, int ngroups, hbt_member_t *mem, long nmem);
#endif
#endif

#endif
