#ifndef HBT_CATALOGUE_H
#define HBT_CATALOGUE_H
/* SUBFIND_HBT catalogue: groups_NNN/fof_subhalo_tab_NNN.hdf5 with GADGET-4 dataset names and per-type member key lists
   (ID, child number) in place of a group-ordered snapshot. */
#if defined(FOF) && defined(SUBFIND_HBT)
#include <vector>
#include "../fof.h"

/* what the finder needs of a group member (collected in fof_save_groups) */
struct hbt_member_t
{
    int GrNr; int Type; MyIDType ID; MyIDType Child; double Mass, Pos[3], Vel[3];
    double H, U; /* gravitational kernel radius; thermal energy per unit mass (gas, else 0) */
    double StarAgeMyr, StarBirthMsun; /* stars (GALSF): age [Myr] and birth mass [Msun], for GroupSFRStars and SubhaloSFRStars; else 0 */
};

/* subhaloes of all groups and the whole catalogue (groups, subhaloes, member keys in subhalo order); collective.
   Grp: this task's groups; mem: this task's group members */
void hbt_subfind(int num, group_properties *Grp, int ngroups, hbt_member_t *mem, long nmem);
/* Catalogues of a run: at snapshots groups_NNN (NNN = snapshot number), between snapshots (TimeBetOnTheFlySubfind) groups_NNNN with
   NNNN from HBT_CATALOGUE_ONLY_FIRST. OutputDir/hbt_catalogues.txt lists every catalogue written (number, time; the last line of a
   number counts), so the previous catalogue is the latest earlier one of either series, also after a restart. Task 0 only:
   hbt_register_catalogue adds a line; hbt_previous_catalogues returns the numbers to try, latest first (listed ones with time < now,
   then unlisted snapshot numbers below num, e.g. a seed from another code). hbt_next_catalogue_only_number is collective; it returns -1
   if a catalogue was already written between the scheduled time and now (a snapshot fell on the same time). */
#define HBT_CATALOGUE_ONLY_FIRST 1000
int hbt_register_catalogue(int num);   /* nonzero: the index line could not be written */
std::vector<int> hbt_previous_catalogues(int num);
int hbt_next_catalogue_only_number(double scheduled);
#endif

#endif
