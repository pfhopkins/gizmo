#ifndef SUBCLOUD_GIZMO_H
#define SUBCLOUD_GIZMO_H
/* SUBCLOUD inside GIZMO (flag SUBCLOUD, needs SUBFIND_HBT): molecular clouds among the gas of the FOF groups. */
#if defined(FOF) && defined(SUBFIND_HBT) && defined(SUBCLOUD)
#include "../hbt/hbt_catalogue.h"
#include "../hbt/hbt_unbind_core.h"

/* the cloud fields of the member record of particle p (called where the group members are collected) */
void subcloud_fill_member(int p, hbt_member_t &m);
/* collective: number and mass of the selected gas cells of the whole volume, kept for the catalogue header */
void subcloud_count_selected(void);
/* task 0, after the subhaloes are known (and after SUBCLUSTER wrote its catalogue): M = the nm group members in global
   (group, type, key) order; msub[i] = subhalo member i is bound to (-1: none); per subhalo its most-bound key; per group its first subhalo */
void subcloud_gizmo(int num, const hbt_unbind_params &up, const hbt_member_t *M, long long nm, const long long *msub, long long nsub,
                    const unsigned long long *sub_mbid, const unsigned long long *sub_mbchild, long long ngroups, const long long *gfirstsub);
#endif

#endif
