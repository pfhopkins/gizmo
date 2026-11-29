#ifndef HBT_SFR_CORE_H
#define HBT_SFR_CORE_H
/* Star formation rate of a catalogue object from its member stars (D37, Uli 2026-11-29): over each window w, the birth
   stellar mass of the members born within the last w (0 <= age < w), divided by w. Inputs are the stars' ages and birth
   masses only (both stored in snapshots), so on the fly and in a snapshot run the result is the same. Not the
   instantaneous gas SFR (GroupSFR). Units: age [Myr], birth mass [Msun], result [Msun / yr]. Host and device safe. */
#define HBT_SFR_NWIN 5
static const double hbt_sfr_windows_myr[HBT_SFR_NWIN] = {1., 5., 10., 20., 40.};

/* add one member to the sums acc[HBT_SFR_NWIN] (birth mass born within each window) */
static inline void hbt_sfr_add(double age_myr, double birth_msun, double *acc)
{
    if(!(birth_msun > 0) || !(age_myr >= 0)) {return;}
    for(int w = 0; w < HBT_SFR_NWIN; w++) {if(age_myr < hbt_sfr_windows_myr[w]) {acc[w] += birth_msun;}}
}

/* sums -> rates [Msun / yr] */
static inline void hbt_sfr_finish(double *acc)
{
    for(int w = 0; w < HBT_SFR_NWIN; w++) {acc[w] /= hbt_sfr_windows_myr[w] * 1.e6;}
}
#endif
