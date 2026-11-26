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
};

/* Grp: this task's groups, sorted by GrNr and contiguous in GrNr across tasks; mem: this task's group members */
void hbt_write_keyed_catalogue(int num, group_properties *Grp, int ngroups, hbt_member_t *mem, long nmem);
#ifdef SUBFIND_HBT
/* SUBFIND_HBT: subhaloes of all groups and the whole catalogue (groups, subhaloes, member keys in subhalo order); collective */
void hbt_subfind(int num, group_properties *Grp, int ngroups, hbt_member_t *mem, long nmem);
/* Catalogues of a run: at snapshots groups_NNN (NNN = snapshot number), between snapshots (TimeBetOnTheFlySubfind) groups_NNNN with
   NNNN from HBT_CATALOGUE_ONLY_FIRST. OutputDir/hbt_catalogues.txt lists every catalogue written (number, time; the last line of a
   number counts), so the previous catalogue is the latest earlier one of either series, also after a restart. Task 0 only:
   hbt_register_catalogue adds a line; hbt_previous_catalogues returns the numbers to try, latest first (listed ones with time < now,
   then unlisted snapshot numbers below num, e.g. a seed from another code). hbt_next_catalogue_only_number is collective. */
#define HBT_CATALOGUE_ONLY_FIRST 1000
#include <vector>
void hbt_register_catalogue(int num);
std::vector<int> hbt_previous_catalogues(int num);
int hbt_next_catalogue_only_number(void);
#endif
#endif

#endif
