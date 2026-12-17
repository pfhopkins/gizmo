/* Driver for test_stella_recoil_tree_momentum.py (one rank): begrun(), then twice a tree build, one feedback pass of the star
   (resolvedism_inject_fb_energy), the tree update with the pending kicks (force_update_tree) and a second tree build:
     full     the star's kernel of the start-up density pass;
     one_ray  a kernel that holds only the nearest gas cell, so the gas kick has nothing to balance it and the star recoils.
   Nothing moves in between, so the two builds have the same nodes and the second one gives every node the momentum of its members.
   "CASE name receivers p_gas p_star p_sum root_updated root_built max_node_difference nodes same_nodes stale_flag", |p| in code units. */
#include <mpi.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include "declarations/allvars.h"
#include "core/proto.h"

struct node_state {double m, s[3], p[3];};

static std::vector<node_state> nodes_now(void)
{
    std::vector<node_state> v(Numnodestree);
    for(int n = 0; n < Numnodestree; n++)
    {
        int no = All.MaxPart + n; v[n].m = Nodes[no].u.d.mass;
        for(int k = 0; k < 3; k++) {v[n].s[k] = Nodes[no].u.d.s[k]; v[n].p[k] = Nodes[no].u.d.mass * Extnodes[no].vs[k] + Extnodes[no].dp[k];} /* kicks not yet turned into velocity count */
    }
    return v;
}

static double norm3(const double *a) {return sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2]);}

static void run_case(const char *name, int star, double h)
{
    for(int i = 0; i < NumPart; i++) {P[i].Vel = {}; P[i].dp = {}; if(P[i].Type == 0) {CellP[i].VelPred = P[i].Vel;}}
    P[star].KernelRadius = h;
    force_treebuild(NumPart, NULL);
    TreeReconstructFlag = 0; TreeMomentsStaleFlag = 0;

    resolvedism_inject_fb_energy();
    int stale = TreeMomentsStaleFlag, nrec = 0;
    double p_gas[3] = {0}, p_star[3] = {0}, p_sum[3], p_abs = 0;
    for(int i = 0; i < NumPart; i++)
    {
        double q[3]; for(int k = 0; k < 3; k++) {q[k] = P[i].Mass * P[i].Vel[k]; ((i == star) ? p_star : p_gas)[k] += q[k];}
        if(i != star && norm3(q) > 0) {nrec++; p_abs += norm3(q);}
    }
    for(int k = 0; k < 3; k++) {p_sum[k] = p_gas[k] + p_star[k];}

    force_update_tree();
    std::vector<node_state> a = nodes_now();
    force_treebuild(NumPart, NULL);
    std::vector<node_state> b = nodes_now();
    int same = (a.size() == b.size()); double dmax = 0;
    for(size_t n = 0; same && n < a.size(); n++)
    {
        double d[3]; for(int k = 0; k < 3; k++) {d[k] = a[n].p[k] - b[n].p[k]; if(a[n].s[k] != b[n].s[k]) {same = 0;}}
        if(a[n].m != b[n].m) {same = 0;}
        dmax = fmax(dmax, norm3(d));
    }
    printf("CASE %s %d %.17g %.17g %.17g %.17g %.17g %.17g %d %d %d\n", name, nrec, p_abs, norm3(p_star), norm3(p_sum), norm3(a[0].p), norm3(b[0].p), dmax, (int) a.size(), same, stale);
    fflush(stdout);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &ThisTask);
    MPI_Comm_size(MPI_COMM_WORLD, &NTask);
    strcpy(ParameterFile, argv[1]);
    RestartFlag = 0; RestartSnapNum = -1;
    for(int i = 0; i < CPU_PARTS; i++) {All.CPU_Sum[i] = CPU_Step[i] = 0;}
    CPUThisRun = 0; WallclockTime = my_second();
    begrun();
    domain_Decomposition(0, 0, 0);
    set_non_standard_physics_for_current_time();
    make_list_of_active_particles(); /* at the start every particle is active */

    int star = -1; for(int i = 0; i < NumPart; i++) {if(P[i].Type == 4) {star = i;}}
    if(star < 0) {printf("no star in the initial conditions\n"); fflush(stdout); MPI_Abort(MPI_COMM_WORLD, 1);}
    P[star].dt_step = (integertime) llround(1.0e3 * SECONDS_PER_YEAR / UNIT_TIME_IN_CGS / All.Timebase_interval); /* 1 kyr of light */
    double r1 = 1e300, r2 = 1e300; /* nearest and second nearest gas cell; the star is in the middle of the box */
    for(int i = 0; i < NumPart; i++)
    {
        if(P[i].Type != 0) {continue;}
        double d[3]; for(int k = 0; k < 3; k++) {d[k] = P[i].Pos[k] - P[star].Pos[k];}
        double r = norm3(d);
        if(r < r1) {r2 = r1; r1 = r;} else if(r < r2) {r2 = r;}
    }
    double h = P[star].KernelRadius;
    run_case("full", star, h);
    run_case("one_ray", star, 0.5 * (r1 + r2));
    MPI_Finalize();
    return 0;
}
