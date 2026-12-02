#ifndef HBT_HOOKS_H
#define HBT_HOOKS_H
/* Where SUBFIND_HBT enters the rest of the code (begrun, init, run, read_ic, fof). Each hook is one macro appended to an existing
   line, so a build without SUBFIND_HBT compiles exactly the upstream code (no line moves, no __LINE__ in an endrun changes).
   The functions are in hbt_subfind.cc. */
#if defined(FOF) && defined(SUBFIND_HBT)
void hbt_check_parameters(void);
void hbt_restart_parameters(double time_between_catalogues);
void hbt_index_drop_later_than(double now);
void hbt_index_start(void);
void hbt_snapshot_softening(int stage);
void hbt_run_cadence(void);
void hbt_fof_check_keys(void);
void hbt_fof_members_begin(void);
void hbt_fof_member(int p, long long grnr);
void hbt_fof_subfind(int num, void *groups, int ngroups);
int hbt_next_catalogue_only_number(double scheduled);

/* begrun.cc, read_parameter_file: the tag, its default, the checks; begrun: restart, start of a run */
#define HBT_HOOK_PARAM_TAGS strcpy(tag[nt], "TimeBetOnTheFlySubfind"); addr[nt] = &All.TimeBetOnTheFlySubfind; id[nt++] = REAL;
#define HBT_HOOK_PARAM_DEFAULTS if(strcmp("TimeBetOnTheFlySubfind",tag[i])==0) {*((double *)addr[i]) = 0; printf("Tag %s (%s) not set in parameter file: defaulting to 0 (subhalo catalogues at snapshots only) \n", tag[i], alternate_tag[i]); continue;}
#define HBT_HOOK_PARAM_CHECKS hbt_check_parameters();
#define HBT_HOOK_RESTART_PARAMS hbt_restart_parameters(all.TimeBetOnTheFlySubfind);
#define HBT_HOOK_START_INDEX hbt_index_start();
/* init.cc: first catalogue-only time; the snapshot's softening (stage 0 before the gas loop, stage 1 before density()) */
#define HBT_HOOK_INIT_CADENCE All.TimeNextOnTheFlySubfind = All.ComovingIntegrationOn ? All.TimeBegin * All.TimeBetOnTheFlySubfind : All.TimeBegin + All.TimeBetOnTheFlySubfind;
#define HBT_HOOK_INIT_SNAPSOFT_SAVE hbt_snapshot_softening(0);
#define HBT_HOOK_INIT_SNAPSOFT hbt_snapshot_softening(1);
/* run.cc: catalogue-only outputs between snapshots */
#define HBT_HOOK_RUN_CADENCE hbt_run_cadence();
/* read_ic.cc: a snapshot run reads the child and generation numbers (the particle keys); appended to the RestartFlag 2 lines */
#define HBT_HOOK_RF3_CHILD_IDS if(RestartFlag == 3) {for(n = 0; n < pc; n++) {P[offset + n].ID_child_number = *ip++;}}
#define HBT_HOOK_RF3_GENERATION_IDS if(RestartFlag == 3) {for(n = 0; n < pc; n++) {P[offset + n].ID_generation = *ip++;}}
/* fof.cc: key check at a catalogue, member collection, the finder */
#define HBT_HOOK_FOF_KEYCHECK(num) if((num) >= 0) {hbt_fof_check_keys();}
#define HBT_HOOK_FOF_MEMBERS_BEGIN hbt_fof_members_begin();
#define HBT_HOOK_FOF_MEMBER(p, grnr) hbt_fof_member((p), (long long)(grnr));
#define HBT_HOOK_FOF_SUBFIND(num) hbt_fof_subfind((num), (void *)Group, Ngroups);
#else
#define HBT_HOOK_PARAM_TAGS
#define HBT_HOOK_PARAM_DEFAULTS
#define HBT_HOOK_PARAM_CHECKS
#define HBT_HOOK_RESTART_PARAMS
#define HBT_HOOK_START_INDEX
#define HBT_HOOK_INIT_CADENCE
#define HBT_HOOK_INIT_SNAPSOFT_SAVE
#define HBT_HOOK_INIT_SNAPSOFT
#define HBT_HOOK_RUN_CADENCE
#define HBT_HOOK_RF3_CHILD_IDS
#define HBT_HOOK_RF3_GENERATION_IDS
#define HBT_HOOK_FOF_KEYCHECK(num)
#define HBT_HOOK_FOF_MEMBERS_BEGIN
#define HBT_HOOK_FOF_MEMBER(p, grnr)
#define HBT_HOOK_FOF_SUBFIND(num)
#endif

#endif
