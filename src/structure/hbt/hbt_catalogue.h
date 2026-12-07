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
#ifdef SUBCLUSTER
    double Age, Metal; /* stellar age in Gyr (stars, else 0); total metal mass fraction */
    unsigned long long Chain; /* KETJU chain of a star (0: none); SUBCLUSTER treats chain members as unsoftened */
#endif
#ifdef SUBCLOUD
    double CloudNH, CloudFH2, CloudTemp, CloudHsml, CloudMetal, CloudU, CloudBirth; /* gas: n_H [cm^-3], H2 mass fraction of H, T [K], hydro kernel radius, metal mass fraction, specific internal energy; stars: formation time */
    long long CloudGen; /* ID generation number */
#endif
};

#ifdef SUBCLUSTER
/* what SUBCLUSTER needs of a star beyond hbt_member_t (stars are few; kept out of the member record of all types) */
#define HBT_STAR_NELEM 7     /* He, C, N, O, Na, Mg, Fe */
#define HBT_STAR_NTHRESH 4   /* birth masses of at least 1, 8, 20, 100 Msun */
struct hbt_star_t
{
    MyIDType ID, Child;
    double BirthMass;                   /* stellar mass the particle was born with [Msun]: the sum of its sampled stars, else its mass */
    double MaxStar;                     /* its most massive sampled star at birth [Msun] */
    double MassAbove[HBT_STAR_NTHRESH]; /* birth mass in its sampled stars at or above each threshold [Msun] */
    double Abund[HBT_STAR_NELEM];       /* mass fractions; -1: the run does not carry the element */
    int Remnant, HasRemnantTag;         /* StellarRemnantType (-1: a live star, or no tag in this build); 1 if the build carries the tag */
};
#endif

/* subhaloes of all groups and the whole catalogue (groups, subhaloes, member keys in subhalo order); collective.
   Grp: this task's groups; mem: this task's group members; stars: this task's hbt_star_t records of the member stars (SUBCLUSTER) */
void hbt_subfind(int num, group_properties *Grp, int ngroups, hbt_member_t *mem, long nmem, const void *stars = 0, long nstars = 0);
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
