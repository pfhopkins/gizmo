#ifndef SUBCLUSTER_GIZMO_H
#define SUBCLUSTER_GIZMO_H
/* SUBCLUSTER inside GIZMO (flag SUBCLUSTER, needs SUBFIND_HBT): called on task 0 by hbt_subfind after the subhaloes are known. */
#if defined(FOF) && defined(SUBFIND_HBT) && defined(SUBCLUSTER)
#include "../hbt/hbt_catalogue.h"
#include "../hbt/hbt_unbind_core.h"

/* M: the nm group members in global (group, type, key) order; gfirst[g]: first member of group g; outorder[j]: member at output
   position j (subhalo by subhalo within each group, then the group's unbound members); per subhalo: group, first output position,
   length, position (3), most-bound key; per group: first subhalo, number of subhaloes, position (3) */
void subcluster_gizmo(int num, const hbt_unbind_params &up, const hbt_member_t *M, long long nm, long long ngroups, const long long *gfirst, const long long *outorder,
                      long long nsub, const long long *sub_group, const long long *sub_first, const long long *sub_len, const double *sub_pos,
                      const unsigned long long *sub_mbid, const unsigned long long *sub_mbchild, const long long *gfirstsub, const long long *gnsub, const double *gpos,
                      const hbt_star_t *stars, long long nstars);   /* stars: records of the member stars, any order (may hold fewer: then the star quantities are 0) */
#endif

#endif
