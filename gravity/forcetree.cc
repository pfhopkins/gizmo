#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../declarations/resolvedism_dgr.h"
#include "../declarations/gpu_rng.h"
#include "../mesh/kernel.h"
#include "tree_pair_kernel.h"
#ifdef RT_TREECOL_HEALPIX
#include "healpix_utils.h"     /* HEALPix pixel geometry: tree columns and per-pixel fluxes */
#endif
#ifdef RT_TREECOL_H2_CO
#include "../cooling/sgchem/sgchem_consts.h"
#endif
static void tree_edits_clear(void); /* force_validate_tree_links bookkeeping, defined with it */
#include <vector>
#include <algorithm>
#include <limits>
#ifdef TREE_REFRESH_INCREMENTAL
static std::vector<int> MomentsDirtyNodes; /* local nodes marked since the last refresh or build */
static long long MomentsDirtyBuild = -1;   /* TreeOpsCount[TREEOPS_BUILD] when the list was started */
static int force_treeupdate_pseudos_norecurse = 0; /* force_treeupdate_pseudos rebuilds one node, not its subtree */
static void force_refresh_node_moments_incremental(void);
#endif
#ifdef TREE_INTEGRITY_AUDITS
static double AuditBuildRootLen = 0;    /* root length at the last whole-tree build: node lengths before any drift widening follow from it */
static int AuditFreshAll = 1;           /* every node's moments were derived at the last build or refresh */
static std::vector<char> AuditNodeFresh; /* else: per node, derived (or installed from its owner) at the last refresh */
static void force_refresh_audit(const char *tag);
static void force_tree_moments_audit(const char *tag);
#endif
#ifdef SUBFIND
#include "../structure/subfind/subfind.h"
#endif

/*! \file forcetree.c
 *  \brief gravitational tree and code for Ewald correction
 *
 *  This file contains the computation of the gravitational force by means
 *  of a tree. The type of tree implemented is a geometrical oct-tree,
 *  starting from a cube encompassing all particles. This cube is
 *  automatically found in the domain decomposition, which also splits up
 *  the global "top-level" tree along node boundaries, moving the particles
 *  of different parts of the tree to separate processors. Tree nodes can
 *  be dynamically updated in drift/kick operations to avoid having to
 *  reconstruct the tree every timestep.
 */
/*!
 * This file was originally part of the GADGET3 code developed by
 * Volker Springel. The code has been modified
 * substantially (condensed, new feedback routines added, many different
 * types of walk and calculations added, structures in memory changed,
 * switched options for nodes, optimizations, new physics modules and
 * calcutions, and new variable/memory conventions added)
 * by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 * Mike Grudic has also made major revisions to code the Hermitian calculations and binary timestepping.
 */


#ifdef KETJU_TYPE4_STARS
/* softening and AGS zeta of particle p as force_treeevaluate uses them: [0] as (local) target, [1] as leaf secondary */
void tree_pair_softening(int p, double *soft, double *zeta)
{
    soft[0] = soft[1] = ForceSoftening_KernelRadius(p); zeta[0] = zeta[1] = 0;
#if defined(ADAPTIVE_GRAVSOFT_FORGAS)
    if(P[p].Type == 0) {if(soft[0] > All.ForceSoftening[P[p].Type]) {zeta[0] = P[p].AGS_zeta;} else {soft[0] = All.ForceSoftening[P[p].Type]; zeta[0] = P[p].AGS_zeta;}}
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORALL)
    if(soft[0] > All.ForceSoftening[P[p].Type]) {zeta[0] = P[p].AGS_zeta;} else {soft[0] = All.ForceSoftening[P[p].Type]; zeta[0] = P[p].AGS_zeta;} /* floor keeps zeta, as force_treeevaluate */
#endif
#ifdef ADAPTIVE_GRAVSOFT_FORGAS
    if(P[p].Type == 0) {zeta[1] = P[p].AGS_zeta;}
#elif defined(ADAPTIVE_GRAVSOFT_FORALL)
    zeta[1] = P[p].AGS_zeta;
#endif
}
#endif

/* function to return the value of the force softening for a given cell/particle, depending on the physics and numerical options */
double ForceSoftening_KernelRadius(int p)
{
#ifdef GALSF_MERGER_STARCLUSTER_PARTICLES
    if(P[p].Type == 4) {return P[p].StarParticleEffectiveSize;} // this variable is defined in force softening terms
    //if(P[p].Type == 4) {return All.ForceSoftening[4] * pow(P[p].Mass / (0.5*(All.MaxMassForParticleSplit/3.01+All.MinMassForParticleMerger/0.49)),0.333);} // alternative 'adaptive' version for constant-resolution runs
    //if(P[p].Type == 4) {return All.ForceSoftening[4] * pow(P[p].Mass*UNIT_MASS_IN_SOLAR / (GALSF_MERGER_STARCLUSTER_PARTICLES),0.333);}
#endif
    
#if defined(ADAPTIVE_GRAVSOFT_FORALL)
    if((1 << P[p].Type) & (ADAPTIVE_GRAVSOFT_FORALL)) {return P[p].AGS_KernelRadius;}
#endif

#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || defined(SELFGRAVITY_OFF) /* softening scale still appears in timestep criterion for problems without self-gravity, so set it adaptively */
#ifdef ADAPTIVE_GRAVSOFT_MAX_SOFT_HARD_LIMIT
    if(P[p].Type == 0) {return DMIN(P[p].KernelRadius, ADAPTIVE_GRAVSOFT_MAX_SOFT_HARD_LIMIT/All.cf_atime);}
#else
    if(P[p].Type == 0) {return P[p].KernelRadius;}
#endif
#endif

#if defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
    if(P[p].Type == 4) {return All.ForceSoftening[P[p].Type] * DMIN(100., DMAX(1., pow(P[p].Mass*UNIT_MASS_IN_SOLAR/100. , 0.33)));}
#endif

#if defined(ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION) /* still playing with criterion below, highly experimental for now */
    if((1 << P[p].Type) & (ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION)) {if((P[p].tidal_tensor_mag_prev>0) && (All.Time>All.TimeBegin)) {return DMIN(1.e2*All.ForceSoftening[P[p].Type] , DMAX(All.ForceSoftening[P[p].Type] , All.ForceSoftening[P[p].Type] + 1.25 * pow( (All.DesNumNgb * All.G * P[p].Mass / P[p].tidal_tensor_mag_prev) , 1./3. )));} else {return 100.*All.ForceSoftening[P[p].Type];}}
#endif

    return All.ForceSoftening[P[p].Type]; // this is the default if nothing was active above
}

/* a member's softening as a node's maxsoft takes it: a sink's kernel radius counts as well */
double force_member_softening(int p)
{
    double soft = ForceSoftening_KernelRadius(p);
#ifdef SINGLE_STAR_SINK_DYNAMICS
    if(P[p].Type == 5 && P[p].KernelRadius > soft) {soft = P[p].KernelRadius;}
#endif
    return soft;
}



/*! auxiliary variable used to set-up non-recursive walk */
static int last;

/* some modules compute neighbor fluxes explicitly within the force-tree: in these cases, we need to
 take extra care about opening leaves to ensure possible neighbors are not missed, so defined a flag below for it */
#if (defined(ADAPTIVE_GRAVSOFT_FORALL) || defined(SINGLE_STAR_SINK_DYNAMICS) || defined(GRAVITY_ACCURATE_FEWBODY_INTEGRATION) || defined(ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION))
#define NEIGHBORS_MUST_BE_COMPUTED_EXPLICITLY_IN_FORCETREE
#endif

/*! length of look-up table for short-range force kernel in TreePM algorithm */
#define NTAB 1000
/*! variables for short-range lookup table */
static float shortrange_table[NTAB], shortrange_table_potential[NTAB];
#ifdef TREE_SHORTRANGE_POT_FROM_FORCE_DIAG
/* STELLA DIAGNOSTIC ADDITION (energy step trace / BUDGET only): inside the softening the walk applies kernel_force(r,h) x S_i but
   stores kernel_pot(r,h) x erfc_i, which is not its potential. U(r) = U(h) - m sum_i S_i [kpot(b_i+1) - kpot(b_i)] over the
   tabindex bins between r and h (S constant per bin, d kpot/dr = kernel_force), with U(h) = -m erfc(h)/h the stored value at h. */
static double tree_shortrange_pot_from_force(double r, double mass, double h, double asmthfac)
{
    double hinv = 1. / h, U = 0, hi = h; int ih = (int) (asmthfac * h), ir = (int) (asmthfac * r);
    if(ih < NTAB) {U = -mass * shortrange_table_potential[ih] * hinv;}
    for(int i = ih; i >= ir; i--)
    {
        double lo = (i == ir) ? r : i / asmthfac;
        if(i < NTAB) {U -= mass * shortrange_table[i] * (kernel_gravity(hi * hinv, hinv, 1, -1) - kernel_gravity(lo * hinv, hinv, 1, -1));}
        hi = lo;
    }
    return U;
}
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
static float shortrange_table_tidal[NTAB];
#endif
/*! toggles after first tree-memory allocation, has only influence on log-files */
static int first_flag = 0;
static int tree_allocated_flag = 0;

/*! Whether tree storage is currently held. The flag is the only record of that, so a caller that must
 *  know -- the particle-capacity resize, which moves the node-index base and so may not run under a
 *  standing tree -- asks here rather than inferring it from MaxNodes or a live pointer. */
int force_tree_is_allocated(void) {return tree_allocated_flag;}

#ifdef BOX_PERIODIC
/*! Size of 3D look-up table for Ewald correction force */
#define EN  64
/*! 3D look-up table for Ewald correction to force and potential. Only one octant is stored, the rest constructed by using the symmetry of the problem */
static MyFloat fcorrx[EN + 1][EN + 1][EN + 1];
static MyFloat fcorry[EN + 1][EN + 1][EN + 1];
static MyFloat fcorrz[EN + 1][EN + 1][EN + 1];
static MyFloat potcorr[EN + 1][EN + 1][EN + 1];
static double fac_intp;
#endif


#if defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC) /* need to do box-wrapping, just refer to our standard box-wrapping macros */
#define GRAVITY_NEAREST_XYZ(x,y,z,sign) NEAREST_XYZ(x,y,z,sign)
#define GRAVITY_NGB_PERIODIC_BOX_LONG_X(x,y,z,sign) NGB_PERIODIC_BOX_LONG_X(x,y,z,sign)
#define GRAVITY_NGB_PERIODIC_BOX_LONG_Y(x,y,z,sign) NGB_PERIODIC_BOX_LONG_Y(x,y,z,sign)
#define GRAVITY_NGB_PERIODIC_BOX_LONG_Z(x,y,z,sign) NGB_PERIODIC_BOX_LONG_Z(x,y,z,sign)
#else /* either the box is not periodic, OR gravity is not, in either case no box-wrapping is needed */
#define GRAVITY_NEAREST_XYZ(x,y,z,sign) /* this is an empty macro: nothing will happen to the variables input here */
#define GRAVITY_NGB_PERIODIC_BOX_LONG_X(x,y,z,sign) (fabs(x)) /* just return absolute values */
#define GRAVITY_NGB_PERIODIC_BOX_LONG_Y(x,y,z,sign) (fabs(y))
#define GRAVITY_NGB_PERIODIC_BOX_LONG_Z(x,y,z,sign) (fabs(z))
#endif

#ifdef TREE_RADIATION_WRAPS_WITHOUT_GRAVITY /* tree radiation and columns use the nearest periodic image even though gravity does not */
#if !defined(BOX_PERIODIC) || !defined(GRAVITY_NOT_PERIODIC)
#error "TREE_RADIATION_WRAPS_WITHOUT_GRAVITY requires BOX_PERIODIC and GRAVITY_NOT_PERIODIC"
#endif
#ifdef PMGRID
#error "TREE_RADIATION_WRAPS_WITHOUT_GRAVITY is not compatible with PMGRID"
#endif
#if !defined(RT_USE_GRAVTREE) && !defined(RT_USE_TREECOL_FOR_NH)
#error "TREE_RADIATION_WRAPS_WITHOUT_GRAVITY requires RT_USE_GRAVTREE or RT_USE_TREECOL_FOR_NH"
#endif
#define RADIATION_NEAREST_XYZ(x,y,z,sign) NEAREST_XYZ(x,y,z,sign)
#else
#define RADIATION_NEAREST_XYZ(x,y,z,sign) GRAVITY_NEAREST_XYZ(x,y,z,sign) /* radiation follows the gravity image */
#endif

/*! This function is a driver routine for constructing the gravitational
 *  oct-tree, which is done by calling a small number of other functions.
 */
int force_treebuild(int npart, struct unbind_data *mp)
{
    int flag, treebuild_retries = 0;
    do
    {
        Numnodestree = force_treebuild_single(npart, mp);
        /* -1 from the build is a genuine node-arena capacity failure (both return sites are
           out-of-nodes); values -2 and -3 are RESERVED for a future needs-ownership-restore
           signal and a hard (non-capacity) failure respectively -- cf. gizmo-cpp 98949019 for
           the taxonomy; the MIN reduce below already gives a more-negative code precedence. */
        MPI_Allreduce(&Numnodestree, &flag, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if(flag == -1)
        {
            /* Bound and abort decided HERE, from the reduced flag and the shared TreeAllocFactor,
               so every rank takes the same branch. Growing past 5.0 (or ~18 growths from the 0.45
               default) means something other than capacity is wrong -- a particle pileup or
               corrupted positions -- and more nodes cannot fix it. */
            if(All.TreeAllocFactor > 5.0 || ++treebuild_retries > 24)
            {
                printf("task %d: force_treebuild: node arena still insufficient at TreeAllocFactor=%g after %d growths -- not a capacity problem. Dumping particles and aborting.\n", ThisTask, All.TreeAllocFactor, treebuild_retries);
                dump_particles();
                endrun(1);
            }
            force_treefree();
            if(ThisTask == 0) {printf("Increasing TreeAllocFactor=%g", All.TreeAllocFactor);}
            All.TreeAllocFactor *= 1.15;
            if(ThisTask == 0) {printf(" new value=%g\n", All.TreeAllocFactor);}
            force_treeallocate((int) (All.TreeAllocFactor * All.MaxPart) + NTopnodes, All.MaxPart);
        }
    }
    while(flag == -1);
    force_flag_localnodes();
    force_exchange_pseudodata();
    force_treeupdate_pseudos(All.MaxPart);
    TreeWalkValidatePending = 0; /* fresh tree: nothing pending from pre-build rearranges */
    tree_edits_clear();
    force_motion_bounds_reset(1); /* every bound is freshly derived here, and the node numbering has changed */
    if(mp == NULL && npart == NumPart) {TreeOpsCount[TREEOPS_BUILD]++; ForceAddElementToTree_CallsSinceBuild = 0; All.NumForcesSinceLastDomainDecomp = 0;} /* whole-tree builds only; subset builds are fof-internal. Both cadence counters measure tree age, so they reset HERE, not at decomposition (every decomposition is followed by a build anyway) */
    if(mp == NULL && npart == NumPart) {for(int i = 0; i < NumPart; i++) {if(P[i].dp[0] != 0 || P[i].dp[1] != 0 || P[i].dp[2] != 0) {P[i].dp = {};}}} /* the nodes hold the current velocities, so the kicks still pending in dp are counted already: flushed later by force_update_tree, they would be counted twice. Conditional: most dp are zero, and an unconditional store dirties a cache line per particle */
#ifdef TREE_INTEGRITY_AUDITS
    {
        /* whole-tree builds only: subset builds legitimately leave particles unreached. The moments audit is
           collective, so the decision is reduced. */
        int whole = (mp == NULL && npart == NumPart), whole_all;
        MPI_Allreduce(&whole, &whole_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if(whole_all) {AuditBuildRootLen = Nodes[All.MaxPart].len; AuditFreshAll = 1; force_tree_full_audit(1, "build"); force_tree_geometry_audit("build");}
    }
#endif

    /* Tree-integrity invariant. N_part is exchanged with the pseudo-particle data and re-accumulated
     * across foreign domains just above, so the root node now counts every particle globally and must
     * agree with All.TotNumPart. A particle inserted under a top node owned by another task gets
     * detached by force_insert_pseudo_particles() and then appears in NO rank's tree: its mass is
     * absent from every multipole moment and the error is otherwise completely silent. This is an
     * integer comparison, which matters -- node masses are MyFloat, so one lost particle in ~1e6
     * is below the accumulated summation error and a mass-based check would miss it.
     * Only meaningful for whole-tree builds; FOF/SUBFIND build over subsets (mp != NULL).
     * Zero-mass particles (e.g. swallowed sinks awaiting cleanup) are legitimately uncounted when
     * they occupy a subtree by themselves, since internal nodes only propagate N_part when mass > 0,
     * so they are allowed for before flagging. Warn rather than abort: a false positive should not
     * be able to kill a long production run, and a warning is enough to stop this being silent. */
    if(mp == NULL)
    {
        int i; long long red_loc[3] = {0, 0, 0}, red_tot[3] = {0, 0, 0};
        for(i = 0; i < NumPart; i++) {if(P[i].Mass <= 0) {red_loc[0]++;}}
        /* whole-set veto, reduced with (not gated on) the zero-mass count: collective SUBFIND builds
           pass mp == NULL with npart = NumPartGroup != NumPart, whose root legitimately holds fewer
           than TotNumPart -- comparing there is a false alarm, not a detached particle. The predicate
           is rank-local, so it rides this reduction (SUM of 0/1 flags is an OR) rather than gating it,
           which would let ranks disagree about entering the collective. */
        red_loc[1] = (npart != NumPart) ? 1 : 0;
        red_loc[2] = NumPart; /* bookkeeping cross-check: sum vs All.TotNumPart, which is hand-maintained at ~6 mutation sites */
        MPI_Allreduce(red_loc, red_tot, 3, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        long long n_zero_tot = red_tot[0], not_whole_any = red_tot[1];
        if(!not_whole_any && red_tot[2] != (long long) All.TotNumPart && ThisTask == 0)
        {
            printf("WARNING: particle bookkeeping drift: sum(NumPart)=%lld but All.TotNumPart=%lld. "
                   "One of the creation/destruction sites mis-updated the global count.\n", red_tot[2], (long long) All.TotNumPart);
            fflush(stdout);
        }
        /* The deficit is measured against the reduced count of particles that actually exist
           (red_tot[2]), not against All.TotNumPart: that global is hand-maintained, and once it has
           drifted -- the case the warning above reports -- a comparison against it would see a
           permanent deficit and buy a decomposition on every step without repairing anything. */
        long long in_tree = (long long) Nodes[All.MaxPart].N_part;
        long long deficit = red_tot[2] - in_tree;
        if(not_whole_any) {deficit = 0;} /* subset build: the count comparison is meaningless */
        if(deficit > n_zero_tot || deficit < 0)
        {
            DomainReconstructFlag = 1; /* self-heal: a deficit at a whole-tree build means ownership has
                drifted from geometry (escaped particles' subtrees are destroyed by the pseudo exchange).
                Rank-uniform: computed from the reduced totals. The next ladder decomposes, and the build
                after it re-covers the missing mass. Audited builds die at the audit instead. */
            if(ThisTask == 0)
            {
                printf("WARNING: tree integrity check failed: root node holds %lld particles, expected %lld "
                       "(deficit %lld, of which %lld zero-mass are allowed; All.TotNumPart=%lld). Particles missing "
                       "from the tree contribute to no rank's multipole moments, so forces are wrong by their mass. "
                       "Requesting a domain decomposition to restore ownership.\n",
                       in_tree, red_tot[2], deficit, n_zero_tot, (long long) All.TotNumPart);
                fflush(stdout);
            }
        }
    }

    TimeOfLastTreeConstruction = All.Time;
    return Numnodestree;
}



/*! Constructs the gravitational oct-tree.
 *
 *  The index convention for accessing tree nodes is the following: the
 *  indices 0...NumPart-1 reference single particles, the indices
 *  All.MaxPart.... All.MaxPart+nodes-1 reference tree nodes. `Nodes_base'
 *  points to the first tree node, while `nodes' is shifted such that
 *  nodes[All.MaxPart] gives the first tree node. Finally, node indices
 *  with values 'All.MaxPart + MaxNodes' and larger indicate "pseudo
 *  particles", i.e. multipole moments of top-level nodes that lie on
 *  different CPUs. If such a node needs to be opened, the corresponding
 *  particle must be exported to that CPU. The 'Extnodes' structure
 *  parallels that of 'Nodes'. Its information is only needed for the hydro
 *  part of the computation. (The data is split onto these two structures
 *  as a tuning measure.  If it is merged into 'Nodes' a somewhat bigger
 *  size of the nodes also for gravity would result, which would reduce
 *  cache utilization slightly.
 */
int force_treebuild_single(int npart, struct unbind_data *mp)
{
    int i, j, k, subnode = 0, shift, parent, numnodes, rep, nfree, th, nn, no;
    struct NODE *nfreep;
    MyFloat lenhalf;
    peanokey key, morton, th_key, *morton_list;
    
    /* create an empty root node  */
    nfree = All.MaxPart;        /* index of first free node */
    nfreep = &Nodes[nfree];    /* select first node */
    nfreep->len = DomainLen;
    nfreep->center = {(MyFloat)DomainCenter[0], (MyFloat)DomainCenter[1], (MyFloat)DomainCenter[2]};
    for(j = 0; j < 8; j++) {nfreep->u.suns[j] = -1;}
    numnodes = 1;
    nfreep++;
    nfree++;
    
    /* create a set of empty nodes corresponding to the top-level domain grid. We need to generate these nodes first to make sure that we have a
     * complete top-level tree which allows the easy insertion of the pseudo-particles at the right place */
    
    if(force_create_empty_nodes(All.MaxPart, 0, 1, 0, 0, 0, &numnodes, &nfree) < 0) {return -1;}
    /* if a high-resolution region in a global tree is used, we need to generate an additional set empty nodes to make sure that we have a complete top-level tree for the high-resolution inset */
    nfreep = &Nodes[nfree];
    parent = -1;            /* note: will not be used below before it is changed */
    morton_list = (peanokey *) mymalloc("morton_list", NumPart * sizeof(peanokey));
    
    /* now we insert all particles */
    for(k = 0; k < npart; k++)
    {
        if(mp) {i = mp[k].index;} else {i = k;}
        rep = 0;
        /* must be the same mapping the domain decomposition assigned ownership with, hence the
         * shared definition rather than a local copy of the expression -- see domain_peano_key() */
        key = domain_peano_key(i, &morton);
        morton_list[i] = morton;
        shift = 3 * (BITS_PER_DIMENSION - 1);
        no = 0;
        while(TopNodes[no].Daughter >= 0)
        {
            no = TopNodes[no].Daughter + (key - TopNodes[no].StartKey) / (TopNodes[no].Size / 8);
            shift -= 3;
            rep++;
        }
        no = TopNodes[no].Leaf;
        th = DomainNodeIndex[no];
        
        while(1)
        {
            if(th >= All.MaxPart)    /* we are dealing with an internal node */
            {
                if(shift >= 0) {subnode = ((morton >> shift) & 7);}
                else
                {
                    subnode = 0;
                    if(P[i].Pos[0] > Nodes[th].center[0]) {subnode += 1;}
                    if(P[i].Pos[1] > Nodes[th].center[1]) {subnode += 2;}
                    if(P[i].Pos[2] > Nodes[th].center[2]) {subnode += 4;}
                }
                
                if(Nodes[th].len < EPSILON_FOR_TREERND_SUBNODE_SPLITTING * ForceSoftening_KernelRadius(i))
                {
                    /* seems like we're dealing with particles at identical (or extremely close) locations. Randomize subnode index to allow tree construction. Note: Multipole moments
                     * of tree are still correct, but this will only happen well below gravitational softening length-scale anyway. */
                    static constexpr uint64_t TREE_INSERT_SUBNODE_RNG_SALT = gizmo_loop_rng_salt("tree_coincident_subnode_insert");
                    subnode = (int) (8.0 * gizmo_gpu_rand_double(gizmo_rng_combine(particle_event_rng_key(i), (uint64_t) i), gizmo_rng_event_counter(TREE_INSERT_SUBNODE_RNG_SALT, (uint64_t)All.Ti_Current, (uint64_t) th))); /* the local index separates exact duplicates; the node index gives a fresh draw at every level */
                    if(subnode >= 8) {subnode = 7;}
                }
                
                nn = Nodes[th].u.suns[subnode];
                shift -= 3;
                
                if(nn >= 0)    /* ok, something is in the daughter slot already, need to continue */
                {
                    parent = th;
                    th = nn;
                    rep++;
                }
                else
                {
                    /* here we have found an empty slot where we can attach the new particle as a leaf. */
                    Nodes[th].u.suns[subnode] = i;
                    break;    /* done for this particle */
                }
            }
            else
            {
                /* We try to insert into a leaf with a single particle.  Need to generate a new internal node at this point. */
                Nodes[parent].u.suns[subnode] = nfree;
                nfreep->len = 0.5 * Nodes[parent].len;
                lenhalf = 0.25 * Nodes[parent].len;
                
                if(subnode & 1) {nfreep->center[0] = Nodes[parent].center[0] + lenhalf;}
                else {nfreep->center[0] = Nodes[parent].center[0] - lenhalf;}
                
                if(subnode & 2) {nfreep->center[1] = Nodes[parent].center[1] + lenhalf;}
                else {nfreep->center[1] = Nodes[parent].center[1] - lenhalf;}
                
                if(subnode & 4) {nfreep->center[2] = Nodes[parent].center[2] + lenhalf;}
                else {nfreep->center[2] = Nodes[parent].center[2] - lenhalf;}
                
                nfreep->u.suns[0] = -1;
                nfreep->u.suns[1] = -1;
                nfreep->u.suns[2] = -1;
                nfreep->u.suns[3] = -1;
                nfreep->u.suns[4] = -1;
                nfreep->u.suns[5] = -1;
                nfreep->u.suns[6] = -1;
                nfreep->u.suns[7] = -1;
                
                if(shift >= 0)
                {
                    th_key = morton_list[th];
                    subnode = ((th_key >> shift) & 7);
                }
                else
                {
                    subnode = 0;
                    if(P[th].Pos[0] > nfreep->center[0]) {subnode += 1;}
                    if(P[th].Pos[1] > nfreep->center[1]) {subnode += 2;}
                    if(P[th].Pos[2] > nfreep->center[2]) {subnode += 4;}
                }
                
                if(nfreep->len < EPSILON_FOR_TREERND_SUBNODE_SPLITTING * ForceSoftening_KernelRadius(th))
                {
                    /* seems like we're dealing with particles at identical (or extremely close) locations. Randomize subnode index to allow tree construction. Note: Multipole moments
                     * of tree are still correct, but this will only happen well below gravitational softening length-scale anyway. */
                    static constexpr uint64_t TREE_DISPLACE_SUBNODE_RNG_SALT = gizmo_loop_rng_salt("tree_coincident_subnode_displace");
                    subnode = (int) (8.0 * gizmo_gpu_rand_double(gizmo_rng_combine(particle_event_rng_key(th), (uint64_t) th), gizmo_rng_event_counter(TREE_DISPLACE_SUBNODE_RNG_SALT, (uint64_t)All.Ti_Current, (uint64_t) nfree)));
                    if(subnode >= 8) {subnode = 7;}
                }
                
                nfreep->u.suns[subnode] = th;
                th = nfree;    /* resume trying to insert the new particle at the newly created internal node */
                numnodes++;
                nfree++;
                nfreep++;
                
                if((numnodes) >= MaxNodes)
                {
                    printf("task %d: maximum number %d of tree-nodes reached for particle %d.\n", ThisTask, MaxNodes, i);
                    /* always report capacity to the caller: the abort decision lives in the
                       force_treebuild driver, taken from the REDUCED flag so every rank agrees --
                       the old rank-local >5.0 endrun here could leave ranks divergent on whether
                       to abort */
                    myfree(morton_list);
                    return -1;
                }
            }
        }
    }
    
    myfree(morton_list);
    
    /* insert the pseudo particles that represent the mass distribution of other domains */
    force_insert_pseudo_particles();
    
    /* Seed Father[] for the recursion below, which is its only writer and only reaches particles
     * the u.suns[] walk visits. A local particle whose position keys into a top-node region owned
     * by another task is inserted under that node, and force_insert_pseudo_particles() above then
     * overwrites u.suns[0] there, detaching the subtree it sits in, so the recursion misses it.
     * Father comes from the LIFO mymalloc arena, so an unwritten slot holds the previous build's
     * value for that particle: usually a valid node index, which consumers then follow, silently
     * attributing the particle to the wrong node (and segfaulting when it is stale enough to fall
     * outside the node array). Consumers already treat a negative entry as "no parent"; seeding
     * -1 makes that convention real, so a missed particle is skipped instead.
     * This bounds the damage, it does not fix the orphaning: the particle is still absent from the
     * tree moments, so forces are still wrong by its mass. */
    for(i = 0; i < All.MaxPart; i++) {Father[i] = -1;}

    /* now compute the multipole moments recursively */
    last = -1;
#if defined(GALSF_RESOLVEDISM_G0_VARIABLE)
    /* G0-FIX (2026-07-06): stellar FUV/LW luminosities MUST be current when node
     * moments are summed. The per-step recompute (run.cc, SF section) runs AFTER
     * some tree builds -> node uv/lw moments summed ZERO stellar luminosity ->
     * G0 far field dead beyond each cell's node-opening radius of a star (~50-70pc)
     * -> 74% of production gas floor-pinned (found via single-star N^2-vs-tree
     * radial test + G0DBG root-node prints; SL and MPI exonerated by experiment).
     * Refresh here so EVERY build (initial, domain-decomp, SF-triggered) is fresh. */
    recompute_resolvedism_fuv_luminosities();
#endif
    force_update_node_recursive(All.MaxPart, -1, -1);
#if defined(GALSF_RESOLVEDISM_G0_VARIABLE) && defined(GALSF_RESOLVEDISM_ISOLATED_FB_TEST)
    { /* G0DBG: root node must carry the total stellar FUV of the local tree */
      double plum=0; int ip_; for(ip_=0;ip_<NumPart;ip_++) {if(P[ip_].Type==4||P[ip_].Type==5) plum+=P[ip_].UV_luminosity;}
      printf("G0DBG_BUILD task=%d t=%g root_uv=%g sumP_uv=%g\n", ThisTask, All.Time,
             (double)(Nodes[All.MaxPart].stellar_lum[RT_FREQ_BIN_FUV_6_8EV] + Nodes[All.MaxPart].stellar_lum[RT_FREQ_BIN_PHOTOELECTRIC]) * RESOLVEDISM_STELLAR_LUM_TO_CGS, plum); fflush(stdout); }
#endif
    
    if(last >= All.MaxPart)
    {
        if(last >= All.MaxPart + MaxNodes) {Nextnode[last - MaxNodes] = -1;}    /* a pseudo-particle */
        else {Nodes[last].u.d.nextnode = -1;}
    }
    else {Nextnode[last] = -1;}
    
    return numnodes;
}



/*! This function recursively creates a set of empty tree nodes which
 *  corresponds to the top-level tree for the domain grid. This is done to
 *  ensure that this top-level tree is always "complete" so that we can easily
 *  associate the pseudo-particles of other CPUs with tree-nodes at a given
 *  level in the tree, even when the particle population is so sparse that
 *  some of these nodes are actually empty.
 */
int force_create_empty_nodes(int no, int topnode, int bits, int x, int y, int z, int *nodecount,
                              int *nextfree)
{
    int i, j, k, n, sub, count;
    MyFloat lenhalf;

    if(TopNodes[topnode].Daughter >= 0)
    {
        for(i = 0; i < 2; i++)
            for(j = 0; j < 2; j++)
                for(k = 0; k < 2; k++)
                {
                    sub = 7 & peano_hilbert_key((x << 1) + i, (y << 1) + j, (z << 1) + k, bits);

                    count = i + 2 * j + 4 * k;

                    Nodes[no].u.suns[count] = *nextfree;

                    lenhalf = 0.25 * Nodes[no].len;
                    Nodes[*nextfree].len = 0.5 * Nodes[no].len;
                    Nodes[*nextfree].center[0] = Nodes[no].center[0] + (2 * i - 1) * lenhalf;
                    Nodes[*nextfree].center[1] = Nodes[no].center[1] + (2 * j - 1) * lenhalf;
                    Nodes[*nextfree].center[2] = Nodes[no].center[2] + (2 * k - 1) * lenhalf;

                    for(n = 0; n < 8; n++)
                        Nodes[*nextfree].u.suns[n] = -1;

                    if(TopNodes[TopNodes[topnode].Daughter + sub].Daughter == -1)
                        DomainNodeIndex[TopNodes[TopNodes[topnode].Daughter + sub].Leaf] = *nextfree;

                    *nextfree = *nextfree + 1;
                    *nodecount = *nodecount + 1;

                    if((*nodecount) >= MaxNodes)
                    {
                        printf("task %d: maximum number MaxNodes=%d of tree-nodes reached."
                               "MaxTopNodes=%d NTopnodes=%d NTopleaves=%d nodecount=%d\n",
                               ThisTask, MaxNodes, MaxTopNodes, NTopnodes, NTopleaves, *nodecount);
                        printf("in create empty nodes\n");
                        return -1; /* capacity signal; the collective abort decision lives in the force_treebuild driver */
                    }

                    if(force_create_empty_nodes(*nextfree - 1, TopNodes[topnode].Daughter + sub,
                                             bits + 1, 2 * x + i, 2 * y + j, 2 * z + k, nodecount, nextfree) < 0)
                        return -1;
                }
    }
    return 0;
}



/*! this function inserts pseudo-particles which will represent the mass
 *  distribution of the other CPUs. Initially, the mass of the
 *  pseudo-particles is set to zero, and their coordinate is set to the
 *  center of the domain-cell they correspond to. These quantities will be
 *  updated later on.
 */
void force_insert_pseudo_particles(void)
{
    int i, index;
    
    for(i = 0; i < NTopleaves; i++)
    {
        index = DomainNodeIndex[i];
        
        if(DomainTask[i] != ThisTask)
            Nodes[index].u.suns[0] = All.MaxPart + MaxNodes + i;
    }
}


/*! this routine determines the multipole moments for a given internal node
 *  and all its subnodes using a recursive computation.  The result is
 *  stored in the Nodes[] structure in the sequence of this tree-walk.
 *
 *  Note that the bitflags-variable for each node is used to store in the
 *  lowest bits some special information: Bit 0 flags whether the node
 *  belongs to the top-level tree corresponding to the domain
 *  decomposition, while Bit 1 signals whether the top-level node is
 *  dependent on local mass/resolution elements.
 */
#ifdef RT_USE_TREECOL_FOR_NH
/* per-particle column species masses into m[]: one definition for walk leaves and node moments; its expansion sites are FMA-sensitive under -O3 -march=native */
#if defined(SINK_ALPHADISK_ACCRETION) && !defined(RT_TREECOL_SHIELDINGLENGTH)
#define TREECOL_SINK_RESERVOIR_MASS_(p, m) if(P[p].Type == 5) {m[TREECOL_GAS] = P[p].Sink_Mass_Reservoir;} /* gas at the inner edge of a disk should not see a hole due to the sink */
#else
#define TREECOL_SINK_RESERVOIR_MASS_(p, m)
#endif
#ifdef RT_TREECOL_DUST_WEIGHTED
#define TREECOL_DUST_MASS_(p, m) m[TREECOL_DUST] = 0; if(P[p].Type == 0) {m[TREECOL_DUST] = resolvedism_cell_DGR_solar(p) * P[p].Mass;}
#else
#define TREECOL_DUST_MASS_(p, m)
#endif
#if defined(RT_TREECOL_H2_CO) && (CHEMISTRYNETWORK != 1) && (CHEMISTRYNETWORK != 2) && (CHEMISTRYNETWORK != 4)
#define TREECOL_CO_MASS_(p, m) m[TREECOL_CO] = 28.0 * CellP[p].TracAbund[ICO] * HYDROGEN_MASSFRAC * P[p].Mass;
#else
#define TREECOL_CO_MASS_(p, m)
#endif
#ifdef RT_TREECOL_H2_CO
#define TREECOL_H2_CO_MASS_(p, m) m[TREECOL_H2] = 0; m[TREECOL_CO] = 0; if(P[p].Type == 0) {m[TREECOL_H2] = 2.0 * CellP[p].TracAbund[IH2] * HYDROGEN_MASSFRAC * P[p].Mass; TREECOL_CO_MASS_(p, m)}
#else
#define TREECOL_H2_CO_MASS_(p, m)
#endif
#define TREECOL_PARTICLE_MASSES(p, m) {m[TREECOL_GAS] = 0; if(P[p].Type == 0) {m[TREECOL_GAS] = P[p].Mass;} TREECOL_SINK_RESERVOIR_MASS_(p, m) TREECOL_DUST_MASS_(p, m) TREECOL_H2_CO_MASS_(p, m)}

/* keep noinline: inlining or moving it changes bits via FMA contraction under -O3 -march=native */
static __attribute__((noinline)) void treecol_particle_masses(int p, double *m) TREECOL_PARTICLE_MASSES(p, m)

/* angular bin of direction d: cube faces (strict > tie-breaking) or HEALPix ring pixel */
static inline int treecol_angular_bin(const double d0, const double d1, const double d2)
{
#ifdef RT_TREECOL_HEALPIX
    long ipix; double v[3] = {d0, d1, d2}; vec2pix_ring(NSIDE, v, &ipix); return (int)ipix;
#else
    if((fabs(d0) > fabs(d1)) && (fabs(d0)>fabs(d2))) {if (d0 > 0) {return 0;} else {return 1;}}
    else if (fabs(d1)>fabs(d2)) {if (d1 > 0) {return 2;} else {return 3;}}
    else {if (d2 > 0) {return 4;} else {return 5;}}
#endif
}
#endif

#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
/* per-particle Stella node moments (luminosity centroid weight, TREE_RAY_PI absorbers); band luminosities are in stellar_lum[] */
struct stella_pmom {double w_lum, ion, nh, hei, heii;};
static inline struct stella_pmom stella_particle_node_moments(int p)
{
    struct stella_pmom m = {0,0,0,0,0};
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
    if(P[p].Type == 4 || P[p].Type == 5) {
        m.w_lum = P[p].UV_luminosity + P[p].LW_luminosity;
#ifdef TREE_RAY_PI
        m.ion = P[p].Ion_luminosity; m.w_lum += m.ion; /* ion-only sources (fixed-Q PI test) must anchor the centroid (2026-07-14) */
#endif
    }
#ifdef TREE_RAY_PI
    if(P[p].Type == 0) { /* PI-band absorber masses, per-H-nucleus abundances: mass_X = A_X * x_X * X_H * m; neutral He = Y*m - He+ - He++ */
        double m_h_x = HYDROGEN_MASSFRAC * P[p].Mass;
#if defined(SGCHEM_EUV_H2) && (N_TRPI_BANDS == 1)
        m.nh = (DMAX(0.0, 1.0 - CellP[p].TracAbund[IHP] - 2.0 * CellP[p].TracAbund[IH2]) + TRPI_H2_per_HI * CellP[p].TracAbund[IH2]) * m_h_x; /* HI-equivalent absorbers */
#else
        m.nh = (1.0 - CellP[p].TracAbund[IHP]) * m_h_x;
#endif
#ifdef TREERAY_PI_HE
        double m_heii = 4.0 * CellP[p].TracAbund[IHEP] * m_h_x, m_heiii = 4.0 * CellP[p].TracAbund[IHEPP] * m_h_x;
        double m_he_tot = (1.0 - HYDROGEN_MASSFRAC - P[p].Metallicity[0]) * P[p].Mass;
        m.heii = m_heii; m.hei = DMAX(0.0, m_he_tot - m_heii - m_heiii);
#endif
    }
#endif
#endif
    return m;
}
#endif

void force_update_node_recursive(int no, int sib, int father)
{
    int j, jj, k, p, pp, nextsib, suns[8], count_particles, multiple_flag;
    MyFloat hmax, vmax, v, divVmax, divVel, mass;
    Vec3<MyFloat> s, vs;
    struct particle_data *pa;
    
#ifdef DM_SCALARFIELD_SCREENING
    Vec3<MyFloat> s_dm, vs_dm; MyFloat mass_dm;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    double cr_injection = 0;
#endif
#ifdef RT_USE_GRAVTREE
    MyFloat stellar_lum[N_RT_FREQ_BINS];
#ifdef CHIMES_STELLAR_FLUXES
    double chimes_stellar_lum_G0[CHIMES_LOCAL_UV_NBINS]={0}, chimes_stellar_lum_ion[CHIMES_LOCAL_UV_NBINS]={0};
#endif
    for(j=0;j<N_RT_FREQ_BINS;j++) {stellar_lum[j]=0;}
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    Vec3<MyFloat> rt_source_lum_s, rt_source_lum_vs;
#endif

    MyFloat maxsoft;

    if(no >= All.MaxPart && no < All.MaxPart + MaxNodes)    /* internal node */
    {
        for(j = 0; j < 8; j++)
            suns[j] = Nodes[no].u.suns[j];    /* this "backup" is necessary because the nextnode entry will overwrite one element (union!) */
        if(last >= 0)
        {
            if(last >= All.MaxPart)
            {
                if(last >= All.MaxPart + MaxNodes)    /* a pseudo-particle */
                    Nextnode[last - MaxNodes] = no;
                else
                    Nodes[last].u.d.nextnode = no;
            }
            else
            {Nextnode[last] = no;}
        }
        
        last = no;
        
#ifdef RT_USE_TREECOL_FOR_NH
        MyFloat treecol_mass[TREECOL_NSPECIES] = {0};
#endif
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
        MyFloat lum_s[3] = {0,0,0};
#ifdef TREE_RAY_PI
        MyFloat ion_luminosity = 0, neutral_h_mass = 0;
#ifdef TREERAY_PI_HE
        MyFloat hei_mass = 0, heii_mass = 0;
#endif
#endif
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
        cr_injection = 0;
#endif
#ifdef RT_USE_GRAVTREE
        for(j=0;j<N_RT_FREQ_BINS;j++) {stellar_lum[j]=0;}
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
        rt_source_lum_s = rt_source_lum_vs = {};
#endif
#ifdef SINK_PHOTONMOMENTUM
        MyFloat sink_lum = 0; Vec3<MyFloat> sink_lum_grad = {};
#endif
#ifdef SINK_CALC_DISTANCES
        MyFloat sink_mass=0; Vec3<MyFloat> sink_pos_times_mass = {};   /* position of each sink particle in the node times its mass; divide by total mass at the end to get COM */
#ifdef SINK_NODE_MOTION_TRACKED
        Vec3<MyFloat> sink_mom = {}, sink_force = {}; int N_SINK = 0;
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
        MyFloat max_feedback_vel=0;
#endif
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
        SymmetricTensor2<MyFloat> tidal_tensorps_prevstep = {};
#endif
#ifdef DM_SCALARFIELD_SCREENING
        mass_dm = 0;
        s_dm = vs_dm = {};
#endif
        mass = 0;
        s = vs = {};
        hmax = 0;
        vmax = 0;
        divVmax = 0;
        count_particles = 0;
        maxsoft = 0;
        
        for(j = 0; j < 8; j++)
        {
            if((p = suns[j]) >= 0)
            {
                /* check if we have a sibling on the same level */
                for(jj = j + 1; jj < 8; jj++)
                    if((pp = suns[jj]) >= 0)
                        break;
                
                if(jj < 8)    /* yes, we do */
                    nextsib = pp;
                else
                    nextsib = sib;
                
                force_update_node_recursive(p, nextsib, no);
                
                if(p >= All.MaxPart)    /* an internal node or pseudo particle */
                {
                    if(p >= All.MaxPart + MaxNodes)    /* a pseudo particle */
                    {
                        /* nothing to be done here because the mass of the
                         * pseudo-particle is still zero. This will be changed
                         * later.
                         */
                    }
                    else
                    {
                        mass += (Nodes[p].u.d.mass);
                        s += Nodes[p].u.d.mass * Nodes[p].u.d.s;
                        vs += Nodes[p].u.d.mass * Extnodes[p].vs;
#ifdef RT_USE_TREECOL_FOR_NH
                        {int ks; for(ks=0; ks<TREECOL_NSPECIES; ks++) {treecol_mass[ks] += Nodes[p].treecol_mass[ks];}}
#endif
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
                        {int kl; for(kl=0;kl<3;kl++) lum_s[kl] += Nodes[p].lum_s[kl];}
#ifdef TREE_RAY_PI
                        ion_luminosity += Nodes[p].ion_luminosity;
                        neutral_h_mass += Nodes[p].neutral_h_mass;
#ifdef TREERAY_PI_HE
                        hei_mass += Nodes[p].hei_mass;
                        heii_mass += Nodes[p].heii_mass;
#endif
#endif
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
                        cr_injection += Nodes[p].cr_injection;
#endif
#ifdef RT_USE_GRAVTREE
                        for(k=0;k<N_RT_FREQ_BINS;k++) {stellar_lum[k] += (Nodes[p].stellar_lum[k]);}
#ifdef CHIMES_STELLAR_FLUXES
                        for (k = 0; k < CHIMES_LOCAL_UV_NBINS; k++)
                        {
                            chimes_stellar_lum_G0[k] += Nodes[p].chimes_stellar_lum_G0[k];
                            chimes_stellar_lum_ion[k] += Nodes[p].chimes_stellar_lum_ion[k];
                        }
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
                        double l_tot=0; for(k=0;k<N_RT_FREQ_BINS;k++) {l_tot += (Nodes[p].stellar_lum[k]);}
                        rt_source_lum_s += l_tot * Nodes[p].rt_source_lum_s;
                        rt_source_lum_vs += l_tot * Extnodes[p].rt_source_lum_vs;
#endif
#ifdef SINK_PHOTONMOMENTUM
                        sink_lum += Nodes[p].sink_lum;
                        sink_lum_grad += Nodes[p].sink_lum * Nodes[p].sink_lum_grad;
#endif
#ifdef SINK_CALC_DISTANCES
                        sink_mass += Nodes[p].sink_mass;
                        sink_pos_times_mass += Nodes[p].sink_mass * Nodes[p].sink_pos;
#ifdef SINK_NODE_MOTION_TRACKED
                        sink_mom += Nodes[p].sink_mass * Nodes[p].sink_vel;
#ifdef SPECIAL_POINT_MOTION
                        sink_force += Nodes[p].sink_mass * Nodes[p].sink_acc;
#endif
                        N_SINK += Nodes[p].N_SINK;
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
                        if(Nodes[p].sink_mass > 0) {max_feedback_vel = DMAX(Nodes[p].MaxFeedbackVel, max_feedback_vel);}
#endif
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
                        {int k; for(k=0;k<6;k++) {tidal_tensorps_prevstep.data[k] += Nodes[p].u.d.mass * Nodes[p].tidal_tensorps_prevstep.data[k];}}
#endif
#ifdef DM_SCALARFIELD_SCREENING
                        mass_dm += (Nodes[p].mass_dm);
                        s_dm += Nodes[p].mass_dm * Nodes[p].s_dm;
                        vs_dm += Nodes[p].mass_dm * Extnodes[p].vs_dm;
#endif
                        if(Nodes[p].u.d.mass > 0) {count_particles += Nodes[p].N_part;} // we're saving the number of particles in the node, so simply add it
                        if(Extnodes[p].hmax > hmax) {hmax = Extnodes[p].hmax;}
                        if(Extnodes[p].vmax > vmax) {vmax = Extnodes[p].vmax;}
                        if(Extnodes[p].divVmax > divVmax) {divVmax = Extnodes[p].divVmax;}
                        
                        /* update of the maximum gravitational softening in the node */
                        if(Nodes[p].maxsoft > maxsoft) {maxsoft = Nodes[p].maxsoft;}
                        
                    }
                }
                else        /* a particle */
                {
                    count_particles++;
                    
                    pa = &P[p];
                    
                    mass += (pa->Mass);
                    s += pa->Mass * pa->Pos;
                    vs += pa->Mass * pa->Vel;
#ifdef RT_USE_TREECOL_FOR_NH
                    {double cm[TREECOL_NSPECIES]; treecol_particle_masses(p, cm); int ks; for(ks=0; ks<TREECOL_NSPECIES; ks++) {treecol_mass[ks] += cm[ks];}}
#endif
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
                    {struct stella_pmom sm = stella_particle_node_moments(p);
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
                    {int kl; for(kl=0;kl<3;kl++) lum_s[kl] += sm.w_lum * P[p].Pos[kl];}
#ifdef TREE_RAY_PI
                    ion_luminosity += sm.ion; neutral_h_mass += sm.nh;
#ifdef TREERAY_PI_HE
                    hei_mass += sm.hei; heii_mass += sm.heii;
#endif
#endif
#endif
                    }
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
                    cr_injection += cr_get_source_injection_rate(p, P, CellP);
#endif
#ifdef RT_USE_GRAVTREE
                    double lum[N_RT_FREQ_BINS];
#ifdef CHIMES_STELLAR_FLUXES
                    double chimes_lum_G0[CHIMES_LOCAL_UV_NBINS];
                    double chimes_lum_ion[CHIMES_LOCAL_UV_NBINS];
                    int active_check = rt_get_source_luminosity_chimes(p,1,lum,chimes_lum_G0, chimes_lum_ion, P, CellP);
#else
                    int active_check = rt_get_source_luminosity(p,1,lum, P, CellP);
#endif
                    if(active_check)
                    {
                        double l_sum = 0; for(k=0;k<N_RT_FREQ_BINS;k++) {stellar_lum[k] += lum[k]; l_sum += lum[k];}
#ifdef CHIMES_STELLAR_FLUXES
                        for (k = 0; k < CHIMES_LOCAL_UV_NBINS; k++)
                        {
                            chimes_stellar_lum_G0[k] += chimes_lum_G0[k];
                            chimes_stellar_lum_ion[k] += chimes_lum_ion[k];
                        }
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
                        rt_source_lum_s += l_sum * pa->Pos;
                        rt_source_lum_vs += l_sum * pa->Vel;
#endif
                    }
#endif
                    
                    
                    
#ifdef SINK_PHOTONMOMENTUM
                    if(pa->Type == 5)
                    {
                        if(pa->Mass>0) // same rule as the leaf: non-accreting sinks can shine
                        {
                            double BHLum = sink_lum_bol(pa->Sink_Mdot, pa->Sink_Mass, p);
                            sink_lum += BHLum;
#if defined(SINK_FOLLOW_ACCRETED_ANGMOM)
                            sink_lum_grad += pa->Sink_Specific_AngMom * BHLum;
#else
                            sink_lum_grad += pa->GradRho * BHLum;
#endif
                        }
                    }
#endif
#ifdef SINK_CALC_DISTANCES
                    if(pa->Type == SPECIAL_POINT_TYPE_FOR_NODE_DISTANCES)
                    {
                        sink_mass += pa->Mass;    /* actual value is not used for distances */
                        sink_pos_times_mass += pa->Mass * pa->Pos;  /* positition times mass; divide by total mass later */
#ifdef SINK_NODE_MOTION_TRACKED
                        N_SINK += 1;
#endif
#ifdef SINK_NODE_MOTION_TRACKED
                        sink_mom += pa->Mass * pa->Vel;
#ifdef SPECIAL_POINT_MOTION
                        sink_force += pa->Mass * pa->Acc_Total_PrevStep;
#endif
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
                        max_feedback_vel = DMAX(pa->MaxFeedbackVel, max_feedback_vel);
#endif
#endif
                    }
#endif
                    
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
                    {int k; for(k=0;k<6;k++) {tidal_tensorps_prevstep.data[k] += pa->Mass * pa->tidal_tensorps_prevstep.data[k];}}
#endif
                    
#ifdef DM_SCALARFIELD_SCREENING
                    if(pa->Type != 0)
                    {
                        mass_dm += (pa->Mass);
                        s_dm += pa->Mass * pa->Pos;
                        vs_dm += pa->Mass * pa->Vel;
                    }
#endif
                    if(pa->Type == 0)
                    {
                        double htmp = DMIN(All.MaxKernelRadius, P[p].KernelRadius);
                        if(htmp > hmax) {hmax = htmp;}
                        divVel = P[p].Particle_DivVel;
                        if(divVel > divVmax) {divVmax = divVel;}
                    }
                    
                    if((v = particle_motion_speed_bound(p)) > vmax) {vmax = v;}
                    
                    /* update of the maximum gravitational softening  */
                    double soft_p = ForceSoftening_KernelRadius(p);
                    if(soft_p > maxsoft) {maxsoft = soft_p;}
#ifdef SINGLE_STAR_SINK_DYNAMICS
                    if(pa->Type == 5) if(P[p].KernelRadius > maxsoft) {maxsoft = P[p].KernelRadius;}
#endif
                }
            }
        }
        
        
        if(mass)
        {
            s /= mass;
            vs /= mass;
        }
        else
        {
            s = Nodes[no].center;
            vs = {};
        }

#ifdef RT_SEPARATELY_TRACK_LUMPOS
        double l_tot=0; for(k=0;k<N_RT_FREQ_BINS;k++) {l_tot += stellar_lum[k];}
        if(l_tot)
        {
            rt_source_lum_s /= l_tot;
            rt_source_lum_vs /= l_tot;
        }
        else
        {
            rt_source_lum_s = Nodes[no].center;
            rt_source_lum_vs = {};
        }
#endif
#ifdef SINK_PHOTONMOMENTUM
        if(sink_lum)
        {
            sink_lum_grad /= sink_lum;
        } else {
            sink_lum_grad = {0, 0, 1};
        }
#endif
#ifdef DM_SCALARFIELD_SCREENING
        if(mass_dm)
        {
            s_dm /= mass_dm;
            vs_dm /= mass_dm;
        }
        else
        {
            s_dm = Nodes[no].center;
            vs_dm = {};
        }
#endif
        
        
        Nodes[no].Ti_current = All.Ti_Current;
        Nodes[no].u.d.mass = mass;
        Nodes[no].u.d.s = s;
        Nodes[no].GravCost = 0;
#ifdef RT_USE_TREECOL_FOR_NH
        {int ks; for(ks=0; ks<TREECOL_NSPECIES; ks++) {Nodes[no].treecol_mass[ks] = treecol_mass[ks];}}
#endif
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
        {int kl; for(kl=0;kl<3;kl++) Nodes[no].lum_s[kl] = lum_s[kl];}
#ifdef TREE_RAY_PI
        Nodes[no].ion_luminosity = ion_luminosity;
        Nodes[no].neutral_h_mass = neutral_h_mass;
#ifdef TREERAY_PI_HE
        Nodes[no].hei_mass = hei_mass;
        Nodes[no].heii_mass = heii_mass;
#endif
#endif
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
        Nodes[no].cr_injection = cr_injection;
#endif
#ifdef RT_USE_GRAVTREE
        for(k=0;k<N_RT_FREQ_BINS;k++) {Nodes[no].stellar_lum[k] = stellar_lum[k];}
#ifdef CHIMES_STELLAR_FLUXES
        for (k = 0; k < CHIMES_LOCAL_UV_NBINS; k++)
        {
            Nodes[no].chimes_stellar_lum_G0[k] = chimes_stellar_lum_G0[k];
            Nodes[no].chimes_stellar_lum_ion[k] = chimes_stellar_lum_ion[k];
        }
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
        Nodes[no].rt_source_lum_s = rt_source_lum_s;
        Extnodes[no].rt_source_lum_vs = rt_source_lum_vs;
        Extnodes[no].rt_source_lum_dp = {};
#endif
#ifdef SINK_PHOTONMOMENTUM
        Nodes[no].sink_lum = sink_lum;
        Nodes[no].sink_lum_grad = sink_lum_grad;
#endif
#ifdef SINK_CALC_DISTANCES
        Nodes[no].sink_mass = sink_mass;
#ifdef SINK_NODE_MOTION_TRACKED
        Nodes[no].N_SINK = N_SINK;
#endif
        if(sink_mass > 0)
        {
            Nodes[no].sink_pos = sink_pos_times_mass / sink_mass;  /* weighted position is sum(pos*mass)/sum(mass) */
#ifdef SINK_NODE_MOTION_TRACKED
            Nodes[no].sink_vel = sink_mom / sink_mass;
#endif
#if defined(SPECIAL_POINT_MOTION)
            Nodes[no].sink_acc = sink_force / sink_mass;
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
            Nodes[no].MaxFeedbackVel = max_feedback_vel;
#endif
        }
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
        {MyFloat inv_mass = 1.0/(mass+MIN_REAL_NUMBER); int k; for(k=0;k<6;k++) {Nodes[no].tidal_tensorps_prevstep.data[k] = tidal_tensorps_prevstep.data[k] * inv_mass;}}
#endif
#ifdef DM_SCALARFIELD_SCREENING
        Nodes[no].s_dm = s_dm;
        Nodes[no].mass_dm = mass_dm;
        Extnodes[no].vs_dm = vs_dm;
        Extnodes[no].dp_dm = {};
#endif
        
        Extnodes[no].Ti_lastkicked = All.Ti_Current;
        Extnodes[no].Flag = GlobFlag;
        Extnodes[no].vs = vs;
        Extnodes[no].hmax = hmax;
        Extnodes[no].vmax = vmax;
        Extnodes[no].divVmax = divVmax;
        Extnodes[no].dp = {};
#ifdef SINK_NODE_MOTION_TRACKED
        Extnodes[no].sink_dp = {}; /* sink_pos/sink_vel are set fresh here, so there is no pending kick to carry */
#endif

        Nodes[no].N_part = count_particles; /* save this value */
        if(count_particles > 1) {multiple_flag = (1 << BITFLAG_MULTIPLEPARTICLES);} else {multiple_flag = 0;} /* this flags that the node represents more than one particle */
        Nodes[no].u.d.bitflags = multiple_flag;
        Nodes[no].maxsoft = maxsoft;
        Nodes[no].u.d.sibling = sib;
        Nodes[no].u.d.father = father;
    }
    else                /* single particle or pseudo particle */
    {
        if(last >= 0)
        {
            if(last >= All.MaxPart)
            {
                if(last >= All.MaxPart + MaxNodes) {Nextnode[last - MaxNodes] = no;} else {Nodes[last].u.d.nextnode = no;}    /* a pseudo-particle */
            } else {Nextnode[last] = no;}
        }
        last = no;
        if(no < All.MaxPart) {Father[no] = father;}    /* only set it for single particles */
    }
}




/*! This function communicates the values of the multipole moments of the
 *  top-level tree-nodes of the domain grid.  This data can then be used to
 *  update the pseudo-particles on each CPU accordingly.
 */
struct DomainNODE /* the top-level leaf moments the owning rank sends to every other rank */
{
    Vec3<MyFloat> s;
    Vec3<MyFloat> vs;
    MyFloat mass;
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    MyFloat gasmass;
#endif
#ifdef RT_USE_TREECOL_FOR_NH
    MyFloat treecol_mass[TREECOL_NSPECIES];
#endif
    MyFloat hmax;
    MyFloat vmax;
    MyFloat divVmax;
    long N_part;
    MyFloat maxsoft;
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    MyFloat cr_injection;
#endif
#ifdef RT_USE_GRAVTREE
    MyFloat stellar_lum[N_RT_FREQ_BINS];
#ifdef CHIMES_STELLAR_FLUXES
    double chimes_stellar_lum_G0[CHIMES_LOCAL_UV_NBINS];
    double chimes_stellar_lum_ion[CHIMES_LOCAL_UV_NBINS];
#endif
#endif
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
    MyFloat lum_s[3]; /* band luminosities travel in stellar_lum[] */
#ifdef TREE_RAY_PI
    MyFloat ion_luminosity, neutral_h_mass;
#ifdef TREERAY_PI_HE
    MyFloat hei_mass, heii_mass;
#endif
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    Vec3<MyFloat> rt_source_lum_s;
    Vec3<MyFloat> rt_source_lum_vs;
#endif
#ifdef SINK_PHOTONMOMENTUM
    MyFloat sink_lum; Vec3<MyFloat> sink_lum_grad;
#endif
#ifdef SINK_CALC_DISTANCES
    MyFloat sink_mass;
    Vec3<MyFloat> sink_pos;
#ifdef SINK_NODE_MOTION_TRACKED
    int N_SINK;
    Vec3<MyFloat> sink_vel;
#ifdef SPECIAL_POINT_MOTION
    Vec3<MyFloat> sink_acc;
#endif
#ifdef  SINGLE_STAR_FB_TIMESTEPLIMIT
    MyFloat MaxFeedbackVel;
#endif
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    SymmetricTensor2<MyFloat> tidal_tensorps_prevstep;
#endif
#ifdef DM_SCALARFIELD_SCREENING
    Vec3<MyFloat> s_dm;
    Vec3<MyFloat> vs_dm;
    MyFloat mass_dm;
#endif
    unsigned int bitflags;
#ifdef PAD_STRUCTURES
    int pad[3];
#endif
};

static void domainnode_pack(struct DomainNODE *dm, int no)
{
    /* read out the multipole moments from the local base cells */
    dm->s = Nodes[no].u.d.s;
    dm->vs = Extnodes[no].vs;
    dm->mass = Nodes[no].u.d.mass;
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    dm->gasmass = Nodes[no].gasmass;
#endif
#ifdef RT_USE_TREECOL_FOR_NH
    {int ks; for(ks=0; ks<TREECOL_NSPECIES; ks++) {dm->treecol_mass[ks] = Nodes[no].treecol_mass[ks];}}
#endif
    dm->hmax = Extnodes[no].hmax;
    dm->vmax = Extnodes[no].vmax;
    dm->divVmax = Extnodes[no].divVmax;
    dm->bitflags = Nodes[no].u.d.bitflags;
    dm->N_part = Nodes[no].N_part;
    dm->maxsoft = Nodes[no].maxsoft;
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    dm->cr_injection = Nodes[no].cr_injection;
#endif
#ifdef RT_USE_GRAVTREE
    int k; for(k=0;k<N_RT_FREQ_BINS;k++) {dm->stellar_lum[k] = Nodes[no].stellar_lum[k];}
#ifdef CHIMES_STELLAR_FLUXES
    for (k = 0; k < CHIMES_LOCAL_UV_NBINS; k++)
    {
        dm->chimes_stellar_lum_G0[k] = Nodes[no].chimes_stellar_lum_G0[k];
        dm->chimes_stellar_lum_ion[k] = Nodes[no].chimes_stellar_lum_ion[k];
    }
#endif
#endif
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
    {int kl; for(kl=0;kl<3;kl++) dm->lum_s[kl] = Nodes[no].lum_s[kl];}
#ifdef TREE_RAY_PI
    dm->ion_luminosity = Nodes[no].ion_luminosity;
    dm->neutral_h_mass = Nodes[no].neutral_h_mass;
#ifdef TREERAY_PI_HE
    dm->hei_mass = Nodes[no].hei_mass;
    dm->heii_mass = Nodes[no].heii_mass;
#endif
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    dm->rt_source_lum_s = Nodes[no].rt_source_lum_s;
    dm->rt_source_lum_vs = Extnodes[no].rt_source_lum_vs;
#endif
#ifdef SINK_PHOTONMOMENTUM
    dm->sink_lum = Nodes[no].sink_lum;
    dm->sink_lum_grad = Nodes[no].sink_lum_grad;
#endif
#ifdef SINK_CALC_DISTANCES
    dm->sink_mass = Nodes[no].sink_mass;
    dm->sink_pos = Nodes[no].sink_pos;
#ifdef SINK_NODE_MOTION_TRACKED
    dm->sink_vel = Nodes[no].sink_vel;
    dm->N_SINK = Nodes[no].N_SINK;
#ifdef SPECIAL_POINT_MOTION
    dm->sink_acc = Nodes[no].sink_acc;
#endif
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
    dm->MaxFeedbackVel = Nodes[no].MaxFeedbackVel;
#endif
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    dm->tidal_tensorps_prevstep = Nodes[no].tidal_tensorps_prevstep;
#endif
#ifdef DM_SCALARFIELD_SCREENING
    dm->s_dm = Nodes[no].s_dm;
    dm->mass_dm = Nodes[no].mass_dm;
    dm->vs_dm = Extnodes[no].vs_dm;
#endif
}

static void domainnode_unpack(const struct DomainNODE *dm, int no)
{
    Nodes[no].u.d.s = dm->s;
    Extnodes[no].vs = dm->vs;
    Nodes[no].u.d.mass = dm->mass;
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    Nodes[no].gasmass = dm->gasmass;
#endif
#ifdef RT_USE_TREECOL_FOR_NH
    {int ks; for(ks=0; ks<TREECOL_NSPECIES; ks++) {Nodes[no].treecol_mass[ks] = dm->treecol_mass[ks];}}
#endif
    Extnodes[no].hmax = dm->hmax;
    Extnodes[no].vmax = dm->vmax;
    Extnodes[no].divVmax = dm->divVmax;
    Nodes[no].N_part = dm->N_part;
    Nodes[no].u.d.bitflags = (Nodes[no].u.d.bitflags & (~((1 << BITFLAG_MULTIPLEPARTICLES)))) | (dm->bitflags & ((1 << BITFLAG_MULTIPLEPARTICLES)));
    Nodes[no].maxsoft = dm->maxsoft;
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    Nodes[no].cr_injection = dm->cr_injection;
#endif
#ifdef RT_USE_GRAVTREE
    int k; for(k=0;k<N_RT_FREQ_BINS;k++) {Nodes[no].stellar_lum[k] = dm->stellar_lum[k];}
#ifdef CHIMES_STELLAR_FLUXES
    for (k = 0; k < CHIMES_LOCAL_UV_NBINS; k++)
    {
        Nodes[no].chimes_stellar_lum_G0[k] = dm->chimes_stellar_lum_G0[k];
        Nodes[no].chimes_stellar_lum_ion[k] = dm->chimes_stellar_lum_ion[k];
    }
#endif
#endif
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
    {int kl; for(kl=0;kl<3;kl++) Nodes[no].lum_s[kl] = dm->lum_s[kl];}
#ifdef TREE_RAY_PI
    Nodes[no].ion_luminosity = dm->ion_luminosity;
    Nodes[no].neutral_h_mass = dm->neutral_h_mass;
#ifdef TREERAY_PI_HE
    Nodes[no].hei_mass = dm->hei_mass;
    Nodes[no].heii_mass = dm->heii_mass;
#endif
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    Nodes[no].rt_source_lum_s = dm->rt_source_lum_s;
    Extnodes[no].rt_source_lum_vs = dm->rt_source_lum_vs;
#endif
#ifdef SINK_PHOTONMOMENTUM
    Nodes[no].sink_lum = dm->sink_lum;
    Nodes[no].sink_lum_grad = dm->sink_lum_grad;
#endif
#ifdef SINK_CALC_DISTANCES
    Nodes[no].sink_mass = dm->sink_mass;
    Nodes[no].sink_pos = dm->sink_pos;
#ifdef SINK_NODE_MOTION_TRACKED
    Nodes[no].sink_vel = dm->sink_vel;
    Nodes[no].N_SINK = dm->N_SINK;
#ifdef SPECIAL_POINT_MOTION
    Nodes[no].sink_acc = dm->sink_acc;
#endif
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
    Nodes[no].MaxFeedbackVel = dm->MaxFeedbackVel;
#endif
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    Nodes[no].tidal_tensorps_prevstep = dm->tidal_tensorps_prevstep;
#endif
#ifdef DM_SCALARFIELD_SCREENING
    Nodes[no].s_dm = dm->s_dm;
    Nodes[no].mass_dm = dm->mass_dm;
    Extnodes[no].vs_dm = dm->vs_dm;
#endif
}

void force_exchange_pseudodata(void)
{
    int i, no, m, ta, recvTask;
    int *recvcounts, *recvoffset;
    struct DomainNODE *DomainMoment;
    
    
    DomainMoment = (struct DomainNODE *) mymalloc("DomainMoment", NTopleaves * sizeof(struct DomainNODE));
    
    for(m = 0; m < DomainSegmentsPerTask; m++)
        for(i = DomainStartList[ThisTask * DomainSegmentsPerTask + m];
            i <= DomainEndList[ThisTask * DomainSegmentsPerTask + m]; i++)
        {
            no = DomainNodeIndex[i];
            
            domainnode_pack(&DomainMoment[i], no);
        }

    /* share the pseudo-particle data accross CPUs: one Allgatherv of each rank's segments packed
       back to back, instead of one per segment (byte copies only, so the result is unchanged) */
    recvcounts = (int *) mymalloc("recvcounts", sizeof(int) * NTask);
    recvoffset = (int *) mymalloc("recvoffset", sizeof(int) * NTask);
    size_t node_bytes = sizeof(struct DomainNODE);
    int ntot = 0;
    for(recvTask = 0; recvTask < NTask; recvTask++)
    {
        int n = 0;
        for(m = 0; m < DomainSegmentsPerTask; m++) {n += DomainEndList[recvTask * DomainSegmentsPerTask + m] - DomainStartList[recvTask * DomainSegmentsPerTask + m] + 1;}
        recvcounts[recvTask] = n * node_bytes;
        recvoffset[recvTask] = ntot * node_bytes;
        ntot += n;
    }
    char *packed = (char *) mymalloc("DomainMomentPacked", IMAX(ntot, 1) * node_bytes);
    for(m = 0, i = recvoffset[ThisTask]; m < DomainSegmentsPerTask; m++)
    {
        int first = DomainStartList[ThisTask * DomainSegmentsPerTask + m], n = DomainEndList[ThisTask * DomainSegmentsPerTask + m] - first + 1;
        if(n > 0) {memcpy(packed + i, &DomainMoment[first], n * node_bytes); i += n * node_bytes;}
    }
    MPI_Allgatherv(MPI_IN_PLACE, recvcounts[ThisTask], MPI_BYTE, packed, recvcounts, recvoffset, MPI_BYTE, MPI_COMM_WORLD);
    for(ta = 0; ta < NTask; ta++)
        for(m = 0, i = recvoffset[ta]; m < DomainSegmentsPerTask; m++)
        {
            int first = DomainStartList[ta * DomainSegmentsPerTask + m], n = DomainEndList[ta * DomainSegmentsPerTask + m] - first + 1;
            if(n > 0) {memcpy(&DomainMoment[first], packed + i, n * node_bytes); i += n * node_bytes;}
        }
    myfree(packed);
    
    myfree(recvoffset);
    myfree(recvcounts);
    
    
    for(ta = 0; ta < NTask; ta++)
        if(ta != ThisTask)
            for(m = 0; m < DomainSegmentsPerTask; m++)
                for(i = DomainStartList[ta * DomainSegmentsPerTask + m]; i <= DomainEndList[ta * DomainSegmentsPerTask + m]; i++)
                {
                    no = DomainNodeIndex[i];
                    
                    domainnode_unpack(&DomainMoment[i], no);
                }
    
    myfree(DomainMoment);
}



/*! This function updates the top-level tree after the multipole moments of
 *  the pseudo-particles have been updated.
 */
void force_treeupdate_pseudos(int no)
{
    int j, p, count_particles, multiple_flag;
    MyFloat hmax, vmax;
    MyFloat divVmax;
    Vec3<MyFloat> s, vs; MyFloat mass;
#ifdef RT_USE_TREECOL_FOR_NH
    MyFloat treecol_mass[TREECOL_NSPECIES] = {0};
#endif

#ifdef COSMIC_RAY_SUBGRID_LEBRON
    double cr_injection = 0;
#endif
#ifdef RT_USE_GRAVTREE
    MyFloat stellar_lum[N_RT_FREQ_BINS]={0};
#endif
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
    MyFloat lum_s_tp[3]={0,0,0};
#ifdef TREE_RAY_PI
    MyFloat ion_luminosity_tp=0, neutral_h_mass_tp=0;
#ifdef TREERAY_PI_HE
    MyFloat hei_mass_tp=0, heii_mass_tp=0;
#endif
#endif
#endif
#ifdef RT_USE_GRAVTREE
#ifdef CHIMES_STELLAR_FLUXES
    double chimes_stellar_lum_G0[CHIMES_LOCAL_UV_NBINS]={0}, chimes_stellar_lum_ion[CHIMES_LOCAL_UV_NBINS]={0};
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    Vec3<MyFloat> rt_source_lum_s, rt_source_lum_vs;
#endif
#ifdef DM_SCALARFIELD_SCREENING
    Vec3<MyFloat> s_dm, vs_dm; MyFloat mass_dm;
#endif
    
    MyFloat maxsoft;
    
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    rt_source_lum_s = rt_source_lum_vs = {};
#endif
#ifdef SINK_PHOTONMOMENTUM
    MyFloat sink_lum = 0; Vec3<MyFloat> sink_lum_grad = {};
#endif
#ifdef SINK_CALC_DISTANCES
    MyFloat sink_mass=0;
    Vec3<MyFloat> sink_pos_times_mass = {};
#ifdef SINK_NODE_MOTION_TRACKED
    Vec3<MyFloat> sink_mom = {};
    int N_SINK = 0;
#ifdef SPECIAL_POINT_MOTION
    Vec3<MyFloat> sink_force = {};
#endif
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
    MyFloat max_feedback_vel=0;
#endif
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    SymmetricTensor2<MyFloat> tidal_tensorps_prevstep = {};
#endif
#ifdef DM_SCALARFIELD_SCREENING
    mass_dm = 0;
    s_dm = vs_dm = {};
#endif
    mass = 0;
    s = vs = {};
    hmax = 0;
    vmax = 0;
    divVmax = 0;
    count_particles = 0;
    maxsoft = 0;
    
    p = Nodes[no].u.d.nextnode;
    
    for(j = 0; j < 8; j++)    /* since we are dealing with top-level nodes, we now that there are 8 consecutive daughter nodes */
    {
        if(p >= All.MaxPart && p < All.MaxPart + MaxNodes)    /* internal node */
        {
#ifdef TREE_REFRESH_INCREMENTAL
            if(!force_treeupdate_pseudos_norecurse)
#endif
            if(Nodes[p].u.d.bitflags & (1 << BITFLAG_INTERNAL_TOPLEVEL)) {force_treeupdate_pseudos(p);}
            
            mass += (Nodes[p].u.d.mass);
#ifdef RT_USE_TREECOL_FOR_NH
            {int ks; for(ks=0; ks<TREECOL_NSPECIES; ks++) {treecol_mass[ks] += Nodes[p].treecol_mass[ks];}}
#endif
            s += Nodes[p].u.d.mass * Nodes[p].u.d.s;
#ifdef COSMIC_RAY_SUBGRID_LEBRON
            cr_injection += Nodes[p].cr_injection;
#endif
#ifdef RT_USE_GRAVTREE
            int k; for(k=0;k<N_RT_FREQ_BINS;k++) {stellar_lum[k] += (Nodes[p].stellar_lum[k]);}
#endif
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
            {int kl; for(kl=0;kl<3;kl++) lum_s_tp[kl] += Nodes[p].lum_s[kl];}
#ifdef TREE_RAY_PI
            ion_luminosity_tp += Nodes[p].ion_luminosity;
            neutral_h_mass_tp += Nodes[p].neutral_h_mass;
#ifdef TREERAY_PI_HE
            hei_mass_tp += Nodes[p].hei_mass;
            heii_mass_tp += Nodes[p].heii_mass;
#endif
#endif
#endif
#ifdef RT_USE_GRAVTREE
#ifdef CHIMES_STELLAR_FLUXES
            for (k = 0; k < CHIMES_LOCAL_UV_NBINS; k++)
            {
                chimes_stellar_lum_G0[k] += Nodes[p].chimes_stellar_lum_G0[k];
                chimes_stellar_lum_ion[k] += Nodes[p].chimes_stellar_lum_ion[k];
            }
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
            double l_tot=0; for(k=0;k<N_RT_FREQ_BINS;k++) {l_tot += (Nodes[p].stellar_lum[k]);}
            rt_source_lum_s += l_tot * Nodes[p].rt_source_lum_s;
            rt_source_lum_vs += l_tot * Extnodes[p].rt_source_lum_vs;
#endif
#ifdef SINK_PHOTONMOMENTUM
            sink_lum += Nodes[p].sink_lum;
            sink_lum_grad += Nodes[p].sink_lum * Nodes[p].sink_lum_grad;
#endif
#ifdef SINK_CALC_DISTANCES
            sink_mass += Nodes[p].sink_mass;
            sink_pos_times_mass += Nodes[p].sink_mass * Nodes[p].sink_pos;
#ifdef SINK_NODE_MOTION_TRACKED
            N_SINK += Nodes[p].N_SINK;
            sink_mom += Nodes[p].sink_mass * Nodes[p].sink_vel;
#ifdef SPECIAL_POINT_MOTION
            sink_force += Nodes[p].sink_mass * Nodes[p].sink_acc;
#endif
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
            if(Nodes[p].sink_mass > 0) {max_feedback_vel = DMAX(max_feedback_vel, Nodes[p].MaxFeedbackVel);}
#endif
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
            {int k; for(k=0;k<6;k++) {tidal_tensorps_prevstep.data[k] += Nodes[p].u.d.mass * Nodes[p].tidal_tensorps_prevstep.data[k];}}
#endif
#ifdef DM_SCALARFIELD_SCREENING
            mass_dm += (Nodes[p].mass_dm);
            s_dm += Nodes[p].mass_dm * Nodes[p].s_dm;
            vs_dm += Nodes[p].mass_dm * Extnodes[p].vs_dm;
#endif
            vs += Nodes[p].u.d.mass * Extnodes[p].vs;
            
            if(Extnodes[p].hmax > hmax) {hmax = Extnodes[p].hmax;}
            if(Extnodes[p].vmax > vmax) {vmax = Extnodes[p].vmax;}
            if(Extnodes[p].divVmax > divVmax) {divVmax = Extnodes[p].divVmax;}
            if(Nodes[p].u.d.mass > 0) {count_particles += Nodes[p].N_part;} // saved, so directly add
            if(Nodes[p].maxsoft > maxsoft) {maxsoft = Nodes[p].maxsoft;}
        }
        else
            endrun(6767);        /* may not happen */
        
        p = Nodes[p].u.d.sibling;
    }
    
    if(mass)
    {
        s /= mass;
        vs /= mass;
    }
    else
    {
        s = Nodes[no].center;
        vs = {};
    }
    
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    double l_tot=0; int kfreq; for(kfreq=0;kfreq<N_RT_FREQ_BINS;kfreq++) {l_tot += stellar_lum[kfreq];}
    if(l_tot)
    {
        rt_source_lum_s /= l_tot;
        rt_source_lum_vs /= l_tot;
    }
    else
    {
        rt_source_lum_s = Nodes[no].center;
        rt_source_lum_vs = {};
    }
#endif
#ifdef SINK_PHOTONMOMENTUM
    if(sink_lum)
    {
        sink_lum_grad /= sink_lum;
    }
    else
    {
        sink_lum_grad = {0, 0, 1};
    }
#endif
#ifdef DM_SCALARFIELD_SCREENING
    if(mass_dm)
    {
        s_dm /= mass_dm;
        vs_dm /= mass_dm;
    }
    else
    {
        s_dm = Nodes[no].center;
        vs_dm = {};
    }
#endif


    Nodes[no].u.d.s = s;
    Extnodes[no].vs = vs;
    Nodes[no].u.d.mass = mass;
#ifdef RT_USE_TREECOL_FOR_NH
    {int ks; for(ks=0; ks<TREECOL_NSPECIES; ks++) {Nodes[no].treecol_mass[ks] = treecol_mass[ks];}}
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    Nodes[no].cr_injection = cr_injection;
#endif
#ifdef RT_USE_GRAVTREE
    int k; for(k=0;k<N_RT_FREQ_BINS;k++) {Nodes[no].stellar_lum[k] = stellar_lum[k];}
#endif
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
    {int kl; for(kl=0;kl<3;kl++) Nodes[no].lum_s[kl] = lum_s_tp[kl];}
#ifdef TREE_RAY_PI
    Nodes[no].ion_luminosity = ion_luminosity_tp;
    Nodes[no].neutral_h_mass = neutral_h_mass_tp;
#ifdef TREERAY_PI_HE
    Nodes[no].hei_mass = hei_mass_tp;
    Nodes[no].heii_mass = heii_mass_tp;
#endif
#endif
#endif
#ifdef RT_USE_GRAVTREE
#ifdef CHIMES_STELLAR_FLUXES
    for (k = 0; k < CHIMES_LOCAL_UV_NBINS; k++)
    {
        Nodes[no].chimes_stellar_lum_G0[k] = chimes_stellar_lum_G0[k];
        Nodes[no].chimes_stellar_lum_ion[k] = chimes_stellar_lum_ion[k];
    }
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    Nodes[no].rt_source_lum_s = rt_source_lum_s;
    Extnodes[no].rt_source_lum_vs = rt_source_lum_vs;
#endif
#ifdef SINK_PHOTONMOMENTUM
    Nodes[no].sink_lum = sink_lum;
    Nodes[no].sink_lum_grad = sink_lum_grad;
#endif
#ifdef SINK_CALC_DISTANCES
    Nodes[no].sink_mass = sink_mass;
#ifdef SINK_NODE_MOTION_TRACKED
    Nodes[no].N_SINK = N_SINK;
#endif
    if(sink_mass > 0)
    {
        Nodes[no].sink_pos = sink_pos_times_mass / sink_mass;
#ifdef SINK_NODE_MOTION_TRACKED
        Nodes[no].sink_vel = sink_mom / sink_mass;
#if defined(SPECIAL_POINT_MOTION)
        Nodes[no].sink_acc = sink_force / sink_mass;
#endif
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
        Nodes[no].MaxFeedbackVel = max_feedback_vel;
#endif
#endif
    }
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    {MyFloat inv_mass = 1.0/(mass+MIN_REAL_NUMBER); int k; for(k=0;k<6;k++) {Nodes[no].tidal_tensorps_prevstep.data[k] = tidal_tensorps_prevstep.data[k] * inv_mass;}}
#endif
#ifdef DM_SCALARFIELD_SCREENING
    Nodes[no].s_dm = s_dm;
    Nodes[no].mass_dm = mass_dm;
    Extnodes[no].vs_dm = vs_dm;
#endif
    
    Extnodes[no].hmax = hmax;
    Extnodes[no].vmax = vmax;
    Extnodes[no].divVmax = divVmax;
    Extnodes[no].Flag = GlobFlag;
    Nodes[no].N_part = count_particles; // record
    if(count_particles > 1) {multiple_flag = (1 << BITFLAG_MULTIPLEPARTICLES);} else {multiple_flag = 0;}
    Nodes[no].u.d.bitflags &= (~((1 << BITFLAG_MULTIPLEPARTICLES)));    /* this clears the bits */
    Nodes[no].u.d.bitflags |= multiple_flag;
    Nodes[no].maxsoft = maxsoft;
}



/*! This function flags nodes in the top-level tree that are dependent on
 *  local particle data.
 */
void force_flag_localnodes(void)
{
    int no, i, m;
    
    /* mark all top-level nodes */
    
    for(i = 0; i < NTopleaves; i++)
    {
        no = DomainNodeIndex[i];
        
        while(no >= 0)
        {
            if(Nodes[no].u.d.bitflags & (1 << BITFLAG_TOPLEVEL)) {break;}
            
            Nodes[no].u.d.bitflags |= (1 << BITFLAG_TOPLEVEL);
            
            no = Nodes[no].u.d.father;
        }
        
        /* mark also internal top level nodes */
        
        no = DomainNodeIndex[i];
        no = Nodes[no].u.d.father;
        
        while(no >= 0)
        {
            if(Nodes[no].u.d.bitflags & (1 << BITFLAG_INTERNAL_TOPLEVEL)) {break;}
            
            Nodes[no].u.d.bitflags |= (1 << BITFLAG_INTERNAL_TOPLEVEL);
            
            no = Nodes[no].u.d.father;
        }
    }
    
    /* mark top-level nodes that contain local particles */
    
    for(m = 0; m < DomainSegmentsPerTask; m++)
        for(i = DomainStartList[ThisTask * DomainSegmentsPerTask + m];
            i <= DomainEndList[ThisTask * DomainSegmentsPerTask + m]; i++)
        {
            no = DomainNodeIndex[i];
            
            if(DomainTask[i] != ThisTask) {endrun(131231231);}
            
            while(no >= 0)
            {
                if(Nodes[no].u.d.bitflags & (1 << BITFLAG_DEPENDS_ON_LOCAL_ELEMENT)) {break;}
                
                Nodes[no].u.d.bitflags |= (1 << BITFLAG_DEPENDS_ON_LOCAL_ELEMENT);
                
                no = Nodes[no].u.d.father;
            }
        }
}


/*! When a new additional resolution element is created, we can put it into the
 *  tree at the position of the spawning element. This is possible
 *  because the Nextnode[] array essentially describes the full tree walk as a
 *  link list. Multipole moments of tree nodes need not be changed -- but ONLY
 *  because every caller debits the child's mass from a co-located parent, so
 *  node total mass and COM are conserved. Type-conditioned moments (gasmass,
 *  stellar_lum, sink_*) are NOT updated here and go stale until the next
 *  refresh/rebuild; hmax/vmax are raised over the whole ancestor chain, and
 *  its boxes are widened to hold the child.
 */
void force_add_element_to_tree(int iparent, int ichild)
{
    ForceAddElementToTree_CallsSinceBuild++;
#ifndef MAINTAIN_TREE_IN_REARRANGE
    /* A pending rebuild means the walk links are (or are about to be) condemned. Splicing into
       them would let a neighbour search prune on one node's bounds while the traversal delivers
       the child through another. Keep only what the rebuild needs -- the child belongs with its
       parent -- and touch nothing else. (cf. gizmo-cpp a06e0073) */
    if(TreeReconstructFlag) {Father[ichild] = Father[iparent]; return;}
#endif
    int no;
    no = Nextnode[iparent];
    Nextnode[iparent] = ichild; // insert new particle into linked list
    Nextnode[ichild] = no; // order correctly
    Father[ichild] = Father[iparent]; // set parent node to be the same
    /* Father[] is seeded to -1 per treebuild, so a negative entry means the parent was never
     * reached by force_update_node_recursive (see the note there) and has no node to update.
     * Indexing Extnodes with it would be a wild write, so leave the opening-criterion fields
     * alone; the child inherits the same -1 and is skipped by the other consumers too. */
    if(Father[iparent] < 0) {return;}
#ifdef TREE_REFRESH_INCREMENTAL
    force_mark_moments_dirty(ichild);
#endif
    TreeAuditMomentsPending = 1; /* the next refresh audits the moments un-strided */
    /* Raise the motion and kernel bounds the child needs over its whole ancestor chain: each of
       those nodes prunes searches by its own bounds, so stopping at the immediate parent leaves the
       child invisible to a query that opens from higher up. The bounds are the CHILD's: for a
       sink-spawn call the parent is the sink, whose kernel radius is the wrong particle's -- that
       both misses a larger gas child and pollutes the gas-hmax bound with sink kernels (the unsafe
       direction for neighbour completeness is the miss). */
    force_raise_motion_bound(ichild);
    force_cover_position(ichild); /* the child need not sit at its parent's position: spawned and split cells are placed a step away */
}



/*! This routine computes the gravitational force for a given local
 *  particle, or for a particle in the communication buffer. Depending on
 *  the value of TypeOfOpeningCriterion, either the geometrical BH
 *  cell-opening criterion, or the `relative' opening criterion is used.
 */
/*! The modern version of this routine handles both the PM-grid and non-PM
 *  cases, unlike the previous version (which used two, redundant, algorithms)
 */
/*! In the TreePM algorithm, the tree is walked only locally around the
 *  target coordinate.  Tree nodes that fall outside a box of half
 *  side-length Rcut= PM_RCUT*PM_ASMTH*MeshSize can be discarded. The short-range
 *  potential is modified by a complementary error function, multiplied
 *  with the Newtonian form. The resulting short-range suppression compared
 *  to the Newtonian force is tabulated, because looking up from this table
 *  is faster than recomputing the corresponding factor, despite the
 *  memory-access panelty (which reduces cache performance) incurred by the
 *  table.
 */
#if defined(GALSF_RESOLVEDISM_G0_VARIABLE) && defined(GALSF_RESOLVEDISM_ISOLATED_FB_TEST)
/* G0DBG2: walk-side flux tallies split by interaction branch (reset+printed in gravtree.cc) */
double G0DBG_fluxP = 0, G0DBG_fluxN = 0; long long G0DBG_nN = 0, G0DBG_nNzero = 0;
#endif
int force_treeevaluate(int target, int mode, int *exportflag, int *exportnodecount, int *exportindex)
{
    struct NODE *nop = 0;
    int no, nodesinlist=0, ptype, ninteractions=0, nexp, task, listindex = 0, maxPart = All.MaxPart;
    long bunchSize = All.BunchSize; int maxNodes = MaxNodes; integertime ti_Current = All.Ti_Current;
    double soft, r2, mass, r, fac_accel, u, h=0, h_p=0, h_inv, h3_inv, h_p_inv, h_p3_inv, u_p, xtmp, aold; xtmp=0; soft=0;
    double fac_pot_unused = 0, fac_tidal_unused = 0, fac2_tidal_unused = 0; (void)fac_pot_unused; (void)fac_tidal_unused; (void)fac2_tidal_unused;
    Vec3<double> pos, dr; Vec3<MyDouble> acc = {};
    double pmass;
    double zeta=0, zeta_sec=0; int ptype_sec=-1;
#if defined(GALSF_RESOLVEDISM_G0_VARIABLE) && defined(GALSF_RESOLVEDISM_ISOLATED_FB_TEST)
    int g0dbg_node = 0;   /* per-interaction: 1 = accepted-node (multipole) interaction */
#endif
#ifdef RT_USE_TREECOL_FOR_NH
    double angular_bin_size = 4*M_PI / RT_USE_TREECOL_FOR_NH, treecol_angular_bins[TREECOL_NSPECIES][RT_USE_TREECOL_FOR_NH] = {};
    double colmass[TREECOL_NSPECIES] = {}; /* column species masses of the current leaf or node */
    (void)angular_bin_size;
#endif
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
    double treecol_UV_flux[NPIX] = {0};
    double treecol_LW_flux[NPIX] = {0};
#ifdef GALSF_RESOLVEDISM_NUV_VARIABLE
    double treecol_NUV_flux[NPIX] = {0};
#endif
#ifdef GALSF_RESOLVEDISM_CELL_FLUX_6_8EV_TOTAL
    double treecol_F68_flux = 0;
#endif
#ifdef GALSF_RESOLVEDISM_OPT_VARIABLE
    double treecol_OPT_flux[NPIX] = {0};
#endif
#ifdef TREE_RAY
    /* TreeRay onion shells (Wunsch+21 style, in-walk; 2026-07-07): per (pixel x
     * log-radial shell), sources deposit UNattenuated flux L/r^2 at exact
     * lum-centroid distance (only the attenuation ORDERING is binned, not the
     * dilution), absorbers deposit the same Sigma = m/area column contribution
     * as treecol. Post-walk sweep in gravtree.cc attenuates shell-by-shell.
     * Shells: log-spaced, dynamic range 10^3 below ShieldingLength; r>SL clamps
     * to the outermost shell (attenuated by the full column); r<SL/1000 to the
     * innermost (effectively unattenuated). */
    double treeray_shell_uv[NPIX*TREE_RAY_NSHELL] = {0}, treeray_shell_lw[NPIX*TREE_RAY_NSHELL] = {0};
#ifdef GALSF_RESOLVEDISM_NUV_VARIABLE
    double treeray_shell_nuv[NPIX*TREE_RAY_NSHELL] = {0};
#endif
#ifdef GALSF_RESOLVEDISM_OPT_VARIABLE
    double treeray_shell_opt[NPIX*TREE_RAY_NSHELL] = {0};
#endif
    double treeray_shell_col[NPIX*TREE_RAY_NSHELL] = {0};
#ifdef TREE_RAY_PI
    double treeray_shell_ion[N_TRPI_BANDS*NPIX*TREE_RAY_NSHELL] = {0};
    double treeray_shell_nh[NPIX*TREE_RAY_NSHELL] = {0};
    double ion_lum = 0, nh_m = 0;
#ifdef TREERAY_PI_HE
    double treeray_shell_hei[NPIX*TREE_RAY_NSHELL] = {0}, treeray_shell_heii[NPIX*TREE_RAY_NSHELL] = {0};
    double hei_m = 0, heii_m = 0;
#endif
#endif
    double treeray_sl_com = All.ShieldingLength / All.cf_atime;   /* shell grid anchor (comoving) */
    double treeray_shell_fac = (double)TREE_RAY_NSHELL / 3.0;     /* shells per dex (range = 3 dex) */
#define TREERAY_SHELL_OF(r2q) ( ((r2q) <= 0) ? 0 : (int)DMAX(0, DMIN(TREE_RAY_NSHELL-1, \
        TREE_RAY_NSHELL-1 + (int)floor(0.5*log10((r2q)/(treeray_sl_com*treeray_sl_com)) * treeray_shell_fac) )) )
#endif
    double g0_flux_dx = 0, g0_flux_dy = 0, g0_flux_dz = 0, g0_flux_r2 = 0; /* luminosity-centroid separation for node flux */
#endif
#if defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)
    Vec3<double> dv;
#endif
#ifdef COMPUTE_JERK_IN_GRAVTREE
    Vec3<double> jerk = {};
#endif
#if defined(SINK_APPROACH_TIME_TRACKED) || defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)
    Vec3<double> vel;
#endif
#ifdef GRAVITY_SPHERICAL_SYMMETRY
    double r_source, r_target, center[3]={0};
#ifdef BOX_PERIODIC
    center[0] = 0.5 * boxSize_X; center[1] = 0.5 * boxSize_Y; center[2] = 0.5 * boxSize_Z;
#endif
#endif
#ifdef PMGRID
    int tabindex; double eff_dist, rcut, asmth, asmthfac, rcut2, dist; dist = 0; rcut = All.Rcut[0]; asmth = All.Asmth[0];
    if(mode != 0 && mode != 1) {printf("%d %d %d %d %d\n", target, mode, *exportflag, *exportnodecount, *exportindex); endrun(444);}
#endif
#ifdef COUNT_MASS_IN_GRAVTREE
    MyFloat tree_mass = 0;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
    int i1, i2; double fac2_tidal, fac_tidal; SymmetricTensor2<MyDouble> tidal_tensorps;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    double cr_injection = 0;
#endif
#ifdef RT_USE_GRAVTREE
    double mass_stellarlum[N_RT_FREQ_BINS]; int k_freq; for(k_freq=0;k_freq<N_RT_FREQ_BINS;k_freq++) {mass_stellarlum[k_freq]=0;}
#ifdef CHIMES_STELLAR_FLUXES
    double chimes_mass_stellarlum_G0[CHIMES_LOCAL_UV_NBINS]={0}, chimes_mass_stellarlum_ion[CHIMES_LOCAL_UV_NBINS]={0}, chimes_flux_G0[CHIMES_LOCAL_UV_NBINS]={0}, chimes_flux_ion[CHIMES_LOCAL_UV_NBINS]={0};
#endif
    Vec3<double> d_stellarlum = {}; int valid_gas_particle_for_rt = 0;
#ifdef RT_OTVET
    SymmetricTensor2<double> RT_ET[N_RT_FREQ_BINS]={};
#endif
#endif
#ifdef SINK_PHOTONMOMENTUM
    double mass_sinklumwt_forradfb=0; // convert bh luminosity to our tree units
#endif
#ifdef TREE_RADIATION_WRAPS_WITHOUT_GRAVITY
    Vec3<double> dr_rad = {}; double r2_rad = 0; int rad_target = 0; /* nearest-image separation for radiation and columns */
#endif
#ifdef GALSF_FB_FIRE_RT_LONGRANGE
    double incident_flux_uv=0, incident_flux_euv=0;
#endif
#ifdef SINK_COMPTON_HEATING
    double incident_flux_agn=0;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    double SubGrid_CosmicRayEnergyDensity = 0;
#endif
#if defined(RT_USE_GRAVTREE_SAVE_RAD_ENERGY)
    double Rad_E_gamma[N_RT_FREQ_BINS]={0};
#endif
#if defined(RT_USE_GRAVTREE_SAVE_RAD_FLUX)
    Vec3<double> Rad_Flux[N_RT_FREQ_BINS]; {int kf; for(kf=0;kf<N_RT_FREQ_BINS;kf++) {Rad_Flux[kf] = {};}}
#endif
#ifdef SINK_CALC_DISTANCES
    double Min_Distance_to_Sink2=MAX_REAL_NUMBER; Vec3<double> Min_xyz_to_Sink = {MAX_REAL_NUMBER,MAX_REAL_NUMBER,MAX_REAL_NUMBER};
#ifdef SPECIAL_POINT_MOTION
    Vec3<double> vel_of_nearest_special = {}, acc_of_nearest_special = {};
#ifdef SPECIAL_POINT_WEIGHTED_MOTION
    double weight_sum_for_special_point_smoothing = 0;
#endif
#endif
#endif
#ifdef SINK_APPROACH_TIME_TRACKED
    double Min_Sink_Approach_Time = MAX_REAL_NUMBER, Min_Sink_Freefall_time = MAX_REAL_NUMBER;
#endif
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
    double Min_Sink_FeedbackTime = MAX_REAL_NUMBER;
#endif
#ifdef DM_SCALARFIELD_SCREENING
    Vec3<double> d_dm = {}; double mass_dm = 0;
#endif
#if defined(SINK_DYNFRICTION_FROMTREE)
    double sink_mass = 0, m_j_eff_for_df = 0;
#endif
#ifdef EVALPOTENTIAL
    double fac_pot; MyDouble pot; pot = 0;
#endif
#ifdef TREE_SHORTRANGE_POT_FROM_FORCE_DIAG
    MyDouble pot_fc_corr = 0;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
    tidal_tensorps = {};
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    double tidal_zeta=0; SymmetricTensor2<MyFloat> i_zeta_tidal_tensorps_prevstep, j_zeta_tidal_tensorps_prevstep;
    if(mode==0) {i_zeta_tidal_tensorps_prevstep=P[target].tidal_tensorps_prevstep;} else {i_zeta_tidal_tensorps_prevstep=GravDataGet[target].tidal_tensorps_prevstep;}
#endif
#endif
    
#ifdef KETJU_REGULARIZATION
    MyIDType source_KetjuChainID = 0;
#ifdef KETJU_TYPE4_STARS
    double ketju_sphere[4] = {0,0,0,0}; /* target's chain sphere (radius 0 = none) */
#endif
#endif
    if(mode == 0)
    {
        pos = P[target].Pos;
        ptype = P[target].Type;
        soft = ForceSoftening_KernelRadius(target);
        aold = All.ErrTolForceAcc * P[target].OldAcc;
        pmass = P[target].Mass;
#if defined(SINK_APPROACH_TIME_TRACKED) || defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)
        vel = P[target].Vel;
#endif
#if defined(SINK_DYNFRICTION_FROMTREE)
        if(ptype == 5) {sink_mass = P[target].Sink_Mass;}
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS)
        if(ptype == 0) {if(soft > All.ForceSoftening[P[target].Type]) {zeta = P[target].AGS_zeta;} else {soft=All.ForceSoftening[P[target].Type]; zeta=P[target].AGS_zeta;}}
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORALL)
        if(soft > All.ForceSoftening[P[target].Type]) {zeta = P[target].AGS_zeta;} else {soft=All.ForceSoftening[P[target].Type]; zeta=P[target].AGS_zeta;}
#endif
#if defined(PMGRID) && defined(PM_PLACEHIGHRESREGION)
        if(pmforce_is_particle_high_res(ptype, P[target].Pos)) {rcut = All.Rcut[1]; asmth = All.Asmth[1];}
#endif
#ifdef KETJU_REGULARIZATION
        source_KetjuChainID = P[target].KetjuChainID;
#ifdef KETJU_TYPE4_STARS
        if(source_KetjuChainID) {for(int ks = 0; ks < 4; ks++) {ketju_sphere[ks] = P[target].KetjuChainSphere[ks];}}
#endif
#endif
    }
    else
    {
        pos = GravDataGet[target].Pos;
        ptype = GravDataGet[target].Type;
        soft = GravDataGet[target].Soft;
        aold = All.ErrTolForceAcc * GravDataGet[target].OldAcc;
        pmass = GravDataGet[target].Mass;
#if defined(SINK_APPROACH_TIME_TRACKED) || defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)
        vel = GravDataGet[target].Vel;
#endif
#if defined(SINK_DYNFRICTION_FROMTREE)
        if(ptype == 5) {sink_mass = GravDataGet[target].Sink_Mass;}
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || defined(ADAPTIVE_GRAVSOFT_FORALL)
        zeta = GravDataGet[target].AGS_zeta;
#endif
#if defined(PMGRID) && defined(PM_PLACEHIGHRESREGION)
        if(pmforce_is_particle_high_res(ptype, GravDataGet[target].Pos)) {rcut = All.Rcut[1]; asmth = All.Asmth[1];}
#endif
#ifdef KETJU_REGULARIZATION
        source_KetjuChainID = GravDataGet[target].KetjuChainID;
#ifdef KETJU_TYPE4_STARS
        if(source_KetjuChainID) {for(int ks = 0; ks < 4; ks++) {ketju_sphere[ks] = GravDataGet[target].KetjuChainSphere[ks];}}
#endif
#endif
    }
    
    
    if(pmass<=0) {return 0;} /* quick check if particle has mass: if not, we won't deal with it */
    int AGS_kernel_shared_BITFLAG = ags_gravity_kernel_shared_BITFLAG(ptype); // determine allowed particle types for correction terms for adaptive gravitational softening terms
#ifdef PMGRID
    rcut2 = rcut * rcut; asmthfac = 0.5 / asmth * (NTAB / 3.0);
#endif
#ifdef RT_USE_GRAVTREE
    if(ptype==0) {if((soft>0)&&(pmass>0)) {valid_gas_particle_for_rt = 1;}}
#if defined(RT_LEBRON) && !defined(RT_USE_GRAVTREE_SAVE_RAD_FLUX)
    double fac_stellum[N_RT_FREQ_BINS];
    if(valid_gas_particle_for_rt)
    {
        double h_eff_phys = soft * pow(VOLUME_NORM_COEFF_FOR_NDIMS/All.DesNumNgb,1./NUMDIMS) * All.cf_atime; // convert from softening kernel extent to effective size, assuming 3D here, and convert to physical code units
        double sigma_particle =  pmass / (h_eff_phys*h_eff_phys); // quick estimate of effective surface density of the target, in physical code units
        double fac_stellum_0 = -All.PhotonMomentum_Coupled_Fraction / (4.*M_PI * C_LIGHT_CODE_REDUCED * sigma_particle * All.G); // this will be multiplied by L/r^2 below, giving acceleration, then extra G because code thinks this is gravity, so put extra G here. everything is in -physical- code units here //
        int kf; for(kf=0;kf<N_RT_FREQ_BINS;kf++) {fac_stellum[kf] = fac_stellum_0*(1 - exp(-rt_kappa(-1,kf, P, CellP)*sigma_particle));} // rt_kappa is in physical code units, so sigma_eff_abs should be also -- approximate surface-density through particle (for checking if we enter optically-thick limit)
    }
#endif
#endif
#ifdef TREE_RADIATION_WRAPS_WITHOUT_GRAVITY
#ifdef RT_USE_TREECOL_FOR_NH
    rad_target = 1; /* columns are computed for every target */
#else
    rad_target = valid_gas_particle_for_rt;
#endif
#endif
#ifdef SINK_SEED_FROM_LOCALGAS_TOTALMENCCRITERIA
    double m_enc_in_rcrit = 0, r_for_total_menclosed = soft; r_for_total_menclosed = DMAX( r_for_total_menclosed , 0.1/(UNIT_LENGTH_IN_KPC*All.cf_atime) ); /* set a baseline Rcrit_min, otherwise we get statistics that are very noisy */
#endif
    
    
    if(mode == 0)
    {
        no = maxPart;        /* root node */
    }
    else
    {
        nodesinlist++;
        no = GravDataGet[target].NodeList[0];
        no = Nodes[no].u.d.nextnode;    /* open it */
    }
    
    while(no >= 0)
    {
        while(no >= 0)
        {
            h=soft; h_p=-1; /* initialize h and h_p, for use below: make sure to do so at the top of each iteration */
#if defined(GALSF_RESOLVEDISM_G0_VARIABLE) && defined(GALSF_RESOLVEDISM_ISOLATED_FB_TEST)
            g0dbg_node = 0;
#endif
            
            if(no < maxPart) /* this is a particle, we will use it */
            {
#ifdef TREE_STAR_STAR_EXCLUDED_TYPE
                /* star-star pairs are summed exactly in star_direct_gravity_compute() (or integrated by RUMI++);
                   taking them here as well would double every such force */
                if((ptype == TREE_STAR_STAR_EXCLUDED_TYPE) && (P[no].Type == TREE_STAR_STAR_EXCLUDED_TYPE)) {no = Nextnode[no]; continue;}
#endif
                /* the index of the node is the index of the particle */
                if(P[no].Ti_current != ti_Current)
                {
#ifdef _OPENMP
#pragma omp critical(_particledriftforce_)
#endif
                    {
                        if(P[no].Ti_current != ti_Current) {drift_particle(no, ti_Current);}
                    }
                }
                dr = P[no].Pos - pos;
                GRAVITY_NEAREST_XYZ(dr[0],dr[1],dr[2],-1);
                r2 = dr.norm_sq();
                mass = P[no].Mass;
                
#ifdef GRAVITY_SPHERICAL_SYMMETRY
                r_source = sqrt(pow(P[no].Pos[0] - center[0],2) + pow(P[no].Pos[1] - center[1],2) + pow(P[no].Pos[2] - center[2],2));
#endif
#if defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)
                dv = P[no].Vel - vel; NGB_SHEARBOX_BOUNDARY_VELCORR_(pos,P[no].Pos,dv,-1);
#endif
#ifdef SINK_APPROACH_TIME_TRACKED
                /* the source velocity this interaction is evaluated at; the Hermite predictor below
                   replaces it, so the (dr, dv) pair feeding Min_Sink_Approach_Time and the binary
                   pairing stays mutually consistent on a Hermite pass instead of mixing a predicted
                   dr with the whole-step-kicked stored Vel */
                Vec3<double> src_vel_asused = P[no].Vel;
#endif
#ifdef HERMITE_INTEGRATION
                /* Hermite-only passes: an inactive Hermite source sits at its KDK-drifted position
                 * with a whole-step-kicked Vel (see do_the_kick), O(dt^2) wrong mid-step, so
                 * re-predict it from its own Old* state as do_hermite_prediction does for the
                 * target. Single-particle branch only: a source inside a node multipole keeps its
                 * drifted position, but SINGLE_STAR_DIRECT_GRAVITY_RADIUS opens star-bearing nodes
                 * nearby, so the close pairs where this matters take this branch. Nothing is
                 * written back. Active sources are skipped: at HermiteOnlyFlag==1 their Old* are
                 * stale and their live Pos is already correct. The KDK pass is untouched, since the
                 * leapfrog's cancellation assumes plain drifted positions.
                 *
                 * The Old* polynomial only interpolates over the source's own step. Past that it
                 * extrapolates outside its convergence radius and, for a close pair, biases the
                 * source along the orbit, which rectifies into COM drift -- so outside the span the
                 * drifted state is kept: lower order, but unbiased. The integer span checks come
                 * first because eligible_for_hermite() is the costly part: it depends only on the
                 * source but runs per pair, and being cross-TU the compiler cannot hoist it. */
                if(HermiteOnlyFlag && !TimeBinActive[P[no].TimeBin]
                   && (ti_Current >= P[no].Ti_begstep)
                   && ((ti_Current - P[no].Ti_begstep) <= P[no].integertime_step())
                   && eligible_for_hermite(no))
                {
                    double hD = get_gravkick_factor(P[no].Ti_begstep, ti_Current, no, 0);
                    dr = P[no].OldPos + (P[no].OldVel + (P[no].Hermite_OldAcc + P[no].OldJerk * (hD/3)) * (hD/2)) * hD - pos;
                    GRAVITY_NEAREST_XYZ(dr[0],dr[1],dr[2],-1);
                    r2 = dr.norm_sq();
#if defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)
                    dv = P[no].OldVel + (P[no].Hermite_OldAcc + P[no].OldJerk * (hD/2)) * hD - vel;
#endif
#ifdef SINK_APPROACH_TIME_TRACKED
                    src_vel_asused = P[no].OldVel + (P[no].Hermite_OldAcc + P[no].OldJerk * (hD/2)) * hD;
#endif
                }
#endif
#ifdef TREE_RADIATION_WRAPS_WITHOUT_GRAVITY
                dr_rad = dr; RADIATION_NEAREST_XYZ(dr_rad[0],dr_rad[1],dr_rad[2],-1); r2_rad = dr_rad.norm_sq();
#endif
#if defined(SINK_DYNFRICTION_FROMTREE)
                m_j_eff_for_df = mass;
#endif
#ifdef RT_USE_TREECOL_FOR_NH
                TREECOL_PARTICLE_MASSES(no, colmass) /* set for every leaf; keep expanded here: a call changes bits via FMA contraction under -O3 -march=native */
#endif
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
                if(P[no].Type == 4 || P[no].Type == 5) {
#ifdef TREE_RADIATION_WRAPS_WITHOUT_GRAVITY
                    g0_flux_dx = dr_rad[0]; g0_flux_dy = dr_rad[1]; g0_flux_dz = dr_rad[2]; g0_flux_r2 = r2_rad;}
#else
                    g0_flux_dx = dr[0]; g0_flux_dy = dr[1]; g0_flux_dz = dr[2]; g0_flux_r2 = r2;}
#endif
#ifdef TREE_RAY_PI
                ion_lum = 0; nh_m = 0;
                if(P[no].Type == 4 || P[no].Type == 5) {ion_lum = P[no].Ion_luminosity;}
                if(P[no].Type == 0) {
                    double m_h_x_w = HYDROGEN_MASSFRAC * P[no].Mass;
                    nh_m = (1.0 - CellP[no].TracAbund[IHP]) * m_h_x_w;
#ifdef TREERAY_PI_HE
                    {double m2 = 4.0*CellP[no].TracAbund[IHEP]*m_h_x_w, m3 = 4.0*CellP[no].TracAbund[IHEPP]*m_h_x_w;
                     double mtot = (1.0 - HYDROGEN_MASSFRAC - P[no].Metallicity[0]) * P[no].Mass;
                     heii_m = m2; hei_m = DMAX(0.0, mtot - m2 - m3);}
#endif
                }
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
                j_zeta_tidal_tensorps_prevstep=P[no].tidal_tensorps_prevstep;
#endif
                
                /* only proceed if the mass is positive and there is separation! */
                if((r2 > 0) && (mass > 0))
                {
                    
#ifdef SINK_CALC_DISTANCES
#ifdef SPECIAL_POINT_WEIGHTED_MOTION
                    if(ptype == SPECIAL_POINT_TYPE_FOR_NODE_DISTANCES)
                    {
                        int kx; double wt_special = weight_function_for_weighted_motion_smoothing(sqrt(r2),1);
                        weight_sum_for_special_point_smoothing += wt_special;
                        vel_of_nearest_special += wt_special * P[no].Vel;
                        acc_of_nearest_special += wt_special * P[no].Acc_Total_PrevStep;
                    }
#endif
                    if(P[no].Type == SPECIAL_POINT_TYPE_FOR_NODE_DISTANCES) /* found a BH particle in grav calc */
                    {
#ifdef SPECIAL_POINT_WEIGHTED_MOTION
                        if(ptype != SPECIAL_POINT_TYPE_FOR_NODE_DISTANCES)
#endif
                            if(r2 < Min_Distance_to_Sink2)    /* is this the closest BH part I've found yet? */
                            {
                                Min_Distance_to_Sink2 = r2;   /* if yes: adjust min bh dist */
                                Min_xyz_to_Sink = dr; /* remember, dr = x_SINK - myx */
#ifdef SPECIAL_POINT_MOTION
                                int kx;
                                vel_of_nearest_special = P[no].Vel;
                                acc_of_nearest_special = P[no].Acc_Total_PrevStep;
#endif
                            }
#ifdef SINK_APPROACH_TIME_TRACKED
                        Vec3<double> sink_dv=src_vel_asused-vel; double vSqr=sink_dv.norm_sq(), M_total=P[no].Mass+pmass, r2soft=SINK_APPROACH_SOURCE_SOFTENING;
                        r2soft = DMAX(r2soft, soft);
                        r2soft *= KERNEL_FAC_FROM_FORCESOFT_TO_PLUMMER;
                        r2soft = r2 + r2soft*r2soft;
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
                        if(ptype == 0) {
                            double tSqr_fb = r2soft /(P[no].MaxFeedbackVel * P[no].MaxFeedbackVel + MIN_REAL_NUMBER);
                            if(tSqr_fb < Min_Sink_FeedbackTime) {Min_Sink_FeedbackTime = tSqr_fb;}
                        } // for gas, add the signal velocity of feedback from the star
#endif
                        double tSqr = r2soft/(vSqr + MIN_REAL_NUMBER), tff4 = r2soft*r2soft*r2soft/(M_total*M_total);

#ifdef KETJU_REGULARIZATION
                        /* MSTAR also integrates a same-chain pair closer than the region radius over the next step (it
                           is within R of a centre whenever one of the two is a centre), so the pair does not set the
                           host step; a pair further apart may leave the chain */
                        if((source_KetjuChainID == 0) || (P[no].KetjuChainID != source_KetjuChainID) || (r2 >= All.KetjuRegionRadius * All.KetjuRegionRadius * All.cf_a2inv))
#endif
                        {
                        if(tSqr < Min_Sink_Approach_Time) {Min_Sink_Approach_Time = tSqr;}
                        if(tff4 < Min_Sink_Freefall_time) {Min_Sink_Freefall_time = tff4;}
                        }
#endif //#ifdef SINGLE_STAR_TIMESTEPPING
                    }
#endif // SINK_CALC_DISTANCES

#ifdef COSMIC_RAY_SUBGRID_LEBRON
                    cr_injection = cr_get_source_injection_rate(no, P, CellP);
#endif

#ifdef RT_USE_GRAVTREE
                    if(valid_gas_particle_for_rt)    /* we have a (valid) gas particle as target */
                    {
#ifdef TREE_RADIATION_WRAPS_WITHOUT_GRAVITY
                        d_stellarlum=dr_rad;
#else
                        d_stellarlum=dr;
#endif
                        double lum[N_RT_FREQ_BINS];
#ifdef CHIMES_STELLAR_FLUXES
                        double chimes_lum_G0[CHIMES_LOCAL_UV_NBINS], chimes_lum_ion[CHIMES_LOCAL_UV_NBINS];
                        int active_check = rt_get_source_luminosity_chimes(no,1,lum, chimes_lum_G0, chimes_lum_ion, P, CellP);
#else
                        int active_check = rt_get_source_luminosity(no,1,lum, P, CellP);
#endif
                        int kf; for(kf=0;kf<N_RT_FREQ_BINS;kf++) {if(active_check) {mass_stellarlum[kf]=lum[kf];} else {mass_stellarlum[kf]=0;}}
#ifdef CHIMES_STELLAR_FLUXES
                        for(kf = 0; kf < CHIMES_LOCAL_UV_NBINS; kf++)
                        {
                            if(active_check) {chimes_mass_stellarlum_G0[kf] = chimes_lum_G0[kf]; chimes_mass_stellarlum_ion[kf] = chimes_lum_ion[kf];} else {chimes_mass_stellarlum_G0[kf] = 0; chimes_mass_stellarlum_ion[kf] = 0;}
                        }
#endif
#ifdef SINK_PHOTONMOMENTUM
                        mass_sinklumwt_forradfb=0;
                        if(P[no].Type == 5 && P[no].Mass > 0)
                        {
                            double bhlum_t = sink_lum_bol(P[no].Sink_Mdot, P[no].Sink_Mass, no);
#if defined(SINK_FOLLOW_ACCRETED_ANGMOM)
                            mass_sinklumwt_forradfb = sink_fb_angleweight(bhlum_t, P[no].Sink_Specific_AngMom, d_stellarlum[0],d_stellarlum[1],d_stellarlum[2]);
#else
                            mass_sinklumwt_forradfb = sink_fb_angleweight(bhlum_t, P[no].GradRho, d_stellarlum[0],d_stellarlum[1],d_stellarlum[2]);
#endif
                        }
#endif
                    }
#endif // RT_USE_GRAVTREE
                    
#ifdef DM_SCALARFIELD_SCREENING
                    if(ptype != 0) {if(P[no].Type == 1) {d_dm = dr; mass_dm = mass;} else {d_dm = {}; mass_dm = 0;}} /* we have a dark matter particle as target */
#endif
                    
                    h_p = ForceSoftening_KernelRadius(no);
                    ptype_sec=P[no].Type; zeta_sec=0; /* set secondary softening and zeta term */
#ifdef ADAPTIVE_GRAVSOFT_FORGAS
                    if(ptype_sec==0) {zeta_sec=P[no].AGS_zeta;}
#elif defined(ADAPTIVE_GRAVSOFT_FORALL)
                    zeta_sec=P[no].AGS_zeta;
#endif
                } // closes (if((r2 > 0) && (mass > 0))) check
                
            }
            else /* we have an  internal node */
            {
                if(no >= maxPart + maxNodes) /* pseudo particle -- this will not be used for calculations below, but needs to be parsed here */
                {
                    if(mode == 0)
                    {
                        if(exportflag[task = DomainTask[no - (maxPart + maxNodes)]] != target)
                        {
                            exportflag[task] = target;
                            exportnodecount[task] = NODELISTLENGTH;
                        }
                        if(exportnodecount[task] == NODELISTLENGTH)
                        {
                            int exitFlag = 0;
#ifdef _OPENMP
#pragma omp critical(_nexportforce_)
#endif
                            {
                                if(Nexport >= bunchSize)
                                {
                                    /* out of buffer space. Need to discard work for this particle and interrupt */
                                    BufferFullFlag = 1;
                                    exitFlag = 1;
                                }
                                else
                                {
                                    nexp = Nexport;
                                    Nexport++;
                                }
                            }
                            if(exitFlag) {return -1;} /* buffer has filled -- important that only this and other buffer-full conditions return the negative condition for the routine */
                            exportnodecount[task] = 0;
                            exportindex[task] = nexp;
                            DataIndexTable[nexp].Task = task;
                            DataIndexTable[nexp].Index = target;
                            DataIndexTable[nexp].IndexGet = nexp;
                        }
                        DataNodeList[exportindex[task]].NodeList[exportnodecount[task]++] =
                        DomainNodeIndex[no - (maxPart + maxNodes)];
                        if(exportnodecount[task] < NODELISTLENGTH) {DataNodeList[exportindex[task]].NodeList[exportnodecount[task]] = -1;}
                    }
                    no = Nextnode[no - maxNodes];
                    continue;
                }
                /* ok we have an internal node on the local processor, need to decide if we open it and go further or keep it */
                nop = &Nodes[no];
                
                if(mode == 1)
                {
                    if(nop->u.d.bitflags & (1 << BITFLAG_TOPLEVEL))    /* we reached a top-level node again, which means that we are done with the branch */
                    {
                        no = -1;
                        continue;
                    }
                }
                mass = nop->u.d.mass;
                if(mass <= 0) /* nothing in the node */
                {
                    no = nop->u.d.sibling;
                    continue;
                }
#ifdef TREE_STAR_STAR_EXCLUDED_TYPE
                /* A star target must take no star mass from the tree, since star_direct_gravity_compute()
                   supplies every star-star pair exactly. This tree carries monopoles only (u.d.mass at
                   u.d.s; there are no quadrupole moments in struct NODE), so removing the sinks is exact
                   rather than an approximation: drop their mass, and shift the node's center of mass to
                   the center of mass of what is left. Both terms are on the same clock -- SINK_NODE_MOTION_TRACKED
                   drifts sink_pos with sink_vel exactly as u.d.s is drifted with vs, and kicks sink_vel
                   from the sinks' own momentum -- so the difference below really is the non-sink COM.
                   Nodes made entirely of stars vanish and are skipped; everything else stays usable at
                   monopole level, so a star target keeps the tree's O(log N) walk instead of having to
                   open every node that happens to contain a star. */
                if((ptype == TREE_STAR_STAR_EXCLUDED_TYPE) && (nop->sink_mass > 0) && (mass - nop->sink_mass <= 0)) {no = nop->u.d.sibling; continue;} /* pure-star node: nothing here for us. Checked before the drift below so we never bother drifting a node we discard; the COM shift itself has to wait until after it. */
#endif
                //if(nop->N_part <= 1)
                if(!(nop->u.d.bitflags & (1 << BITFLAG_MULTIPLEPARTICLES)))
                {
                    if(mass) /* open cell */
                    {
                        no = nop->u.d.nextnode;
                        continue;
                    }
                }
#if defined(KETJU_REGULARIZATION) && defined(KETJU_TYPE4_STARS)
                /* chain member: open every node overlapping its chain sphere, so same-chain partners are exact leaf pairs (as the negative half-kicks assume) */
                if(source_KetjuChainID != 0 && ketju_sphere[3] > 0) {
                    double dks[3] = {nop->center[0] - ketju_sphere[0], nop->center[1] - ketju_sphere[1], nop->center[2] - ketju_sphere[2]};
                    GRAVITY_NEAREST_XYZ(dks[0],dks[1],dks[2],-1);
                    double reach = ketju_sphere[3] + 0.866025404 * nop->len; /* node bounding radius = len*sqrt(3)/2 */
                    if(dks[0]*dks[0] + dks[1]*dks[1] + dks[2]*dks[2] < reach*reach) {no = nop->u.d.nextnode; continue;}
                }
#endif
#if defined(KETJU_REGULARIZATION) && !defined(SINGLE_STAR_DIRECT_GRAVITY) && !defined(KETJU_TYPE4_STARS)
                /* A chain member takes every star exactly. The negative half-kicks remove its same-chain pairs as
                   exact softened forces, so a partner left inside a node monopole leaves that node's error in the
                   member's kick. Same-chain pairs can lie beyond SINGLE_STAR_DIRECT_GRAVITY_RADIUS, and the
                   relative criterion stops opening once a close partner dominates |a|. */
                if((ptype == 5) && (source_KetjuChainID != 0) && (nop->N_SINK > 0)) {no = nop->u.d.nextnode; continue;}
#endif
                if(nop->Ti_current != ti_Current) // add this so that threads arriving here after the the node has been drifted do not have to enter critical at all!
                {
#ifdef _OPENMP
#pragma omp critical(_nodedriftforce_)
#endif
                    {
                        if(nop->Ti_current != ti_Current) {force_drift_node(no, ti_Current);}
                    }
                }

#ifdef TREE_STAR_STAR_EXCLUDED_TYPE
                /* Remove the sinks from this node for a star target: star-star pairs come exactly from
                   star_direct_gravity_compute(), so taking them here too would double them. The tree
                   carries monopoles only (u.d.mass at u.d.s -- struct NODE has no quadrupole moments),
                   so this subtraction is exact rather than approximate: drop the sink mass and move the
                   center of mass to that of what remains. Both terms are on the same clock, since
                   SINK_NODE_MOTION_TRACKED drifts sink_pos with sink_vel exactly as u.d.s is drifted with vs
                   -- which is also why this sits after force_drift_node above. Doing it this way means a
                   star target keeps the ordinary O(log N) walk; the alternative, opening every node that
                   contains a star, costs an extra O(N_star log N) node visits per star target.
                   Note mass is reduced here, before the opening criteria below, so they judge the node on
                   the mass actually being used. */
                if((ptype == TREE_STAR_STAR_EXCLUDED_TYPE) && (nop->sink_mass > 0))
                {
                    double mass_nosink = mass - nop->sink_mass;
                    dr = (nop->u.d.s * mass - nop->sink_pos * nop->sink_mass) / mass_nosink - pos;
                    mass = mass_nosink;
                }
                else {dr = nop->u.d.s - pos;}
#else
                dr = nop->u.d.s - pos;
#endif
                GRAVITY_NEAREST_XYZ(dr[0],dr[1],dr[2],-1);
                r2 = dr.norm_sq();
#ifdef PMGRID
                if(r2 > rcut2) /* check whether we can stop walking along this branch */
                {
                    eff_dist = rcut + 0.5 * nop->len;
                    dist = GRAVITY_NGB_PERIODIC_BOX_LONG_X(nop->center[0] - pos[0], nop->center[1] - pos[1], nop->center[2] - pos[2], -1);
                    if(dist > eff_dist) {no = nop->u.d.sibling; continue;}
                    dist = GRAVITY_NGB_PERIODIC_BOX_LONG_Y(nop->center[0] - pos[0], nop->center[1] - pos[1], nop->center[2] - pos[2], -1);
                    if(dist > eff_dist) {no = nop->u.d.sibling; continue;}
                    dist = GRAVITY_NGB_PERIODIC_BOX_LONG_Z(nop->center[0] - pos[0], nop->center[1] - pos[1], nop->center[2] - pos[2], -1);
                    if(dist > eff_dist) {no = nop->u.d.sibling; continue;}
                }
#endif // PMGRID //
#ifdef NEIGHBORS_MUST_BE_COMPUTED_EXPLICITLY_IN_FORCETREE
                Vec3<double> d_nc = nop->center - pos;
                GRAVITY_NEAREST_XYZ(d_nc[0],d_nc[1],d_nc[2],-1); /* find the closest image in the given box size  */
                double dist_to_center2 = d_nc.norm_sq();
                double dist_to_open = DMAX(soft , nop->maxsoft) + nop->len*1.73205/2.0;
                if(dist_to_center2  < dist_to_open*dist_to_open) /* check if any portion the cell lies within the interaction range, then open cell */
                {
                    no = nop->u.d.nextnode;
                    continue;
                }
#else
                if(h < nop->maxsoft) // compare primary softening to node maximum
                {
                    if(r2 < nop->maxsoft * nop->maxsoft) {no = nop->u.d.nextnode; continue;} // inside node maxsoft, continue down tree
                }
#endif
                if(All.ErrTolTheta)    /* check Barnes-Hut opening criterion */
                {
                    if(nop->len * nop->len > r2 * All.ErrTolTheta * All.ErrTolTheta) /* open cell */
                    {
                        no = nop->u.d.nextnode;
                        continue;
                    }
                }
#ifndef GRAVITY_HYBRID_OPENING_CRIT
                else        /* check relative opening criterion */
#else
                    if(!(All.Ti_Current == 0 && RestartFlag != 1))
#endif
                    {
                        /* force node to open if we are within the gravitational softening length */
                        if((r2 < (soft+0.6*nop->len)*(soft+0.6*nop->len)) || (r2 < (nop->maxsoft+0.6*nop->len)*(nop->maxsoft+0.6*nop->len)))
                        {
                            no = nop->u.d.nextnode;
                            continue;
                        }
                        if(mass * nop->len * nop->len > r2 * r2 * aold) /* open cell */
                        {
                            no = nop->u.d.nextnode;
                            continue;
                        }
                        /* check in addition whether we lie inside the cell */
                        if(GRAVITY_NGB_PERIODIC_BOX_LONG_X(nop->center[0] - pos[0], nop->center[1] - pos[1], nop->center[2] - pos[2], -1) < 0.60 * nop->len)
                        {
                            if(GRAVITY_NGB_PERIODIC_BOX_LONG_Y(nop->center[0] - pos[0], nop->center[1] - pos[1], nop->center[2] - pos[2], -1) < 0.60 * nop->len)
                            {
                                if(GRAVITY_NGB_PERIODIC_BOX_LONG_Z(nop->center[0] - pos[0], nop->center[1] - pos[1], nop->center[2] - pos[2], -1) < 0.60 * nop->len)
                                {
                                    no = nop->u.d.nextnode;
                                    continue;
                                }
                            }
                        }
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_DIRECT_GRAVITY_RADIUS)
                        if(ptype == 5) {
                            if((nop->N_SINK > 0) && (r2 < pow(SINGLE_STAR_DIRECT_GRAVITY_RADIUS/UNIT_LENGTH_IN_AU + 0.6*nop->len,2))) // we are a star looking at another star within the specified radius, open cell to get direct force summation
                            {
                                no = nop->u.d.nextnode;
                                continue;
                            }
                        }
#endif
                    }
                
#ifdef TREE_RADIATION_WRAPS_WITHOUT_GRAVITY
                dr_rad = dr; RADIATION_NEAREST_XYZ(dr_rad[0],dr_rad[1],dr_rad[2],-1); r2_rad = dr_rad.norm_sq();
                if(rad_target && (r2_rad < r2)) /* node is nearer through the periodic wrap: re-apply the opening criteria at that distance */
                {
                    int open_for_radiation = 0;
#ifdef NEIGHBORS_MUST_BE_COMPUTED_EXPLICITLY_IN_FORCETREE
                    Vec3<double> d_nc_rad = nop->center - pos; RADIATION_NEAREST_XYZ(d_nc_rad[0],d_nc_rad[1],d_nc_rad[2],-1);
                    double dist_to_open_rad = DMAX(soft , nop->maxsoft) + nop->len*1.73205/2.0;
                    if(d_nc_rad.norm_sq() < dist_to_open_rad*dist_to_open_rad) {open_for_radiation = 1;}
#else
                    if((h < nop->maxsoft) && (r2_rad < nop->maxsoft * nop->maxsoft)) {open_for_radiation = 1;}
#endif
                    if(All.ErrTolTheta) {if(nop->len * nop->len > r2_rad * All.ErrTolTheta * All.ErrTolTheta) {open_for_radiation = 1;}}
#ifndef GRAVITY_HYBRID_OPENING_CRIT
                    else
#else
                    if(!(All.Ti_Current == 0 && RestartFlag != 1))
#endif
                    {
                        if((r2_rad < (soft+0.6*nop->len)*(soft+0.6*nop->len)) || (r2_rad < (nop->maxsoft+0.6*nop->len)*(nop->maxsoft+0.6*nop->len))) {open_for_radiation = 1;}
                        if(mass * nop->len * nop->len > r2_rad * r2_rad * aold) {open_for_radiation = 1;}
                        if((NGB_PERIODIC_BOX_LONG_X(nop->center[0] - pos[0], nop->center[1] - pos[1], nop->center[2] - pos[2], -1) < 0.60 * nop->len) &&
                           (NGB_PERIODIC_BOX_LONG_Y(nop->center[0] - pos[0], nop->center[1] - pos[1], nop->center[2] - pos[2], -1) < 0.60 * nop->len) &&
                           (NGB_PERIODIC_BOX_LONG_Z(nop->center[0] - pos[0], nop->center[1] - pos[1], nop->center[2] - pos[2], -1) < 0.60 * nop->len)) {open_for_radiation = 1;}
                    }
                    if(open_for_radiation) {no = nop->u.d.nextnode; continue;}
                }
#endif
                /* ok we will be using this node, can now set variables that depend on it */
                h_p = nop->maxsoft;
                zeta_sec = 0; ptype_sec = -1; /* set secondary softening and zeta terms */
#ifdef RT_USE_TREECOL_FOR_NH
                {int ks; for(ks=0; ks<TREECOL_NSPECIES; ks++) {colmass[ks] = nop->treecol_mass[ks];}}
#endif
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
#ifdef TREE_RAY_PI
                ion_lum = nop->ion_luminosity;
                nh_m = nop->neutral_h_mass;
#ifdef TREERAY_PI_HE
                hei_m = nop->hei_mass; heii_m = nop->heii_mass;
#endif
#endif
                /* flux geometry: evaluate 1/r^2 and the HEALPix direction at the node's
                 * LUMINOSITY centroid, not the mass COM. A gas-dominated node's mass center
                 * can sit tens of pc from its stars: measured 0.67x flux deficit at 113 pc
                 * (windres single-star box) purely from the COM offset. lum_s is the
                 * unnormalized Sum (L_uv+L_lw)*pos over the node's stars. */
                {
                    double wl = ((nop->stellar_lum[RT_FREQ_BIN_FUV_6_8EV] + nop->stellar_lum[RT_FREQ_BIN_PHOTOELECTRIC]) + nop->stellar_lum[RT_FREQ_BIN_LYMAN_WERNER]) * RESOLVEDISM_STELLAR_LUM_TO_CGS; /* lum_s is erg/s-weighted */
#ifdef TREE_RAY_PI
                    wl += ion_lum; /* include ionizing band: ion-only nodes (fixed-Q PI test) otherwise get no centroid (2026-07-14) */
#endif
                    if(wl > 0) {
                        g0_flux_dx = nop->lum_s[0]/wl - pos[0];
                        g0_flux_dy = nop->lum_s[1]/wl - pos[1];
                        g0_flux_dz = nop->lum_s[2]/wl - pos[2];
                        RADIATION_NEAREST_XYZ(g0_flux_dx, g0_flux_dy, g0_flux_dz, -1);
                        g0_flux_r2 = g0_flux_dx*g0_flux_dx + g0_flux_dy*g0_flux_dy + g0_flux_dz*g0_flux_dz;
                    }
                }
#if defined(GALSF_RESOLVEDISM_G0_VARIABLE) && defined(GALSF_RESOLVEDISM_ISOLATED_FB_TEST)
                g0dbg_node = 1;
#endif
#endif
#ifdef GRAVITY_SPHERICAL_SYMMETRY
                r_source = sqrt(pow(nop->u.d.s[0] - center[0],2) + pow(nop->u.d.s[1] - center[1],2) + pow(nop->u.d.s[2] - center[2],2));
#endif
#if defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)
                dv = Extnodes[no].vs - vel; NGB_SHEARBOX_BOUNDARY_VELCORR_(pos,nop->u.d.s,dv,-1);
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
                cr_injection = nop->cr_injection;
#endif
                
#ifdef RT_USE_GRAVTREE
                if(valid_gas_particle_for_rt)    /* we have a (valid) gas particle as target */
                {
                    int kf; for(kf=0;kf<N_RT_FREQ_BINS;kf++) {mass_stellarlum[kf] = nop->stellar_lum[kf];}
#ifdef CHIMES_STELLAR_FLUXES
                    for(kf = 0; kf < CHIMES_LOCAL_UV_NBINS; kf++)
                    {
                        chimes_mass_stellarlum_G0[kf] = nop->chimes_stellar_lum_G0[kf];
                        chimes_mass_stellarlum_ion[kf] = nop->chimes_stellar_lum_ion[kf];
                    }
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
                    d_stellarlum = nop->rt_source_lum_s - pos;
#ifdef TREE_RADIATION_WRAPS_WITHOUT_GRAVITY
                    RADIATION_NEAREST_XYZ(d_stellarlum[0],d_stellarlum[1],d_stellarlum[2],-1);
#else
                    GRAVITY_NEAREST_XYZ(d_stellarlum[0],d_stellarlum[1],d_stellarlum[2],-1);
#endif
#elif defined(TREE_RADIATION_WRAPS_WITHOUT_GRAVITY)
                    d_stellarlum = dr_rad;
#else
                    d_stellarlum = dr;
#endif
#ifdef SINK_PHOTONMOMENTUM
                    mass_sinklumwt_forradfb = sink_fb_angleweight(nop->sink_lum, nop->sink_lum_grad, d_stellarlum[0],d_stellarlum[1],d_stellarlum[2]);
#endif
                }
#endif // RT_USE_GRAVTREE
                
#ifdef DM_SCALARFIELD_SCREENING
                if(ptype != 0) {d_dm = nop->s_dm - pos; mass_dm = nop->mass_dm;} else {d_dm = {}; mass_dm = 0;} /* we have a dark matter particle as target */
#endif
#if defined(SINK_DYNFRICTION_FROMTREE)
                m_j_eff_for_df = (nop->u.d.mass) / (nop->N_part);
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
                j_zeta_tidal_tensorps_prevstep=nop->tidal_tensorps_prevstep;
#endif
                
#ifdef SINK_CALC_DISTANCES // NOTE: moved this to AFTER the checks for node opening, because we only want to record BH positions from the nodes that actually get used for the force calculation - MYG
#ifdef SPECIAL_POINT_WEIGHTED_MOTION
                if(ptype == SPECIAL_POINT_TYPE_FOR_NODE_DISTANCES)
                {
                    int kx; double wt_special = weight_function_for_weighted_motion_smoothing(sqrt(r2),1);
                    weight_sum_for_special_point_smoothing += wt_special;
                    vel_of_nearest_special = Extnodes[no].vs;
                    acc_of_nearest_special = {}; /* no accel for now, that will be computed later, but keep this if needed */
                }
#endif
                if(nop->sink_mass > 0)        /* found a node with non-zero BH mass */
                {
                    Vec3<double> sink_dr = nop->sink_pos - pos;  /* SHEA:  now using sink_pos instead of center */
                    GRAVITY_NEAREST_XYZ(sink_dr[0],sink_dr[1],sink_dr[2],-1);
                    double sink_r2 = sink_dr.norm_sq(); // + (nop->len)*(nop->len);
#ifdef SPECIAL_POINT_WEIGHTED_MOTION
                    if(ptype != SPECIAL_POINT_TYPE_FOR_NODE_DISTANCES)
#endif
                        if(sink_r2 < Min_Distance_to_Sink2)
                        {
                            Min_Distance_to_Sink2 = sink_r2; Min_xyz_to_Sink = sink_dr; /* remember, dr = x_SINK - myx */
#ifdef SPECIAL_POINT_MOTION
                            int kx;
                            vel_of_nearest_special = nop->sink_vel;
                            acc_of_nearest_special = nop->sink_acc;
#endif
                        }
#ifdef SINK_APPROACH_TIME_TRACKED
                    Vec3<double> sink_dv = nop->sink_vel - vel; double vSqr=sink_dv.norm_sq(), M_total=nop->sink_mass+pmass, r2soft;
                    r2soft = DMAX(SINK_APPROACH_SOURCE_SOFTENING, soft) * KERNEL_FAC_FROM_FORCESOFT_TO_PLUMMER; r2soft = sink_r2 + r2soft*r2soft;
                    double tSqr = r2soft/(vSqr + MIN_REAL_NUMBER), tff4 = r2soft*r2soft*r2soft/(M_total*M_total);
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
                    if(ptype == 0) {
                        double tSqr_fb = r2soft /(nop->MaxFeedbackVel * nop->MaxFeedbackVel + MIN_REAL_NUMBER);
                        if(tSqr_fb < Min_Sink_FeedbackTime) {Min_Sink_FeedbackTime = tSqr_fb;}
                    } // for gas, add the signal velocity of feedback from the star
#endif
#if defined(STARS_APPROACH_TIMESTEP) && defined(KETJU_REGULARIZATION)
                    if((source_KetjuChainID == 0) || (sink_r2 >= All.KetjuRegionRadius * All.KetjuRegionRadius * All.cf_a2inv)) /* nodes carry no IDs: within the region radius of a chain member they hold its partners, which MSTAR integrates */
#endif
                    {
                    if(tSqr < Min_Sink_Approach_Time) {Min_Sink_Approach_Time = tSqr;}
                    if(tff4 < Min_Sink_Freefall_time) {Min_Sink_Freefall_time = tff4;}
                    }
#endif //#ifdef SINGLE_STAR_TIMESTEPPING
                }
#endif // SINK_CALC_DISTANCES
                
            } /* ok we've completed all the opening criteria -- we will keep this node or particle as-is */
            
            
            
            
            if((r2 > 0) && (mass > 0)
              ) // only go forward if mass positive and there is separation -- this is check for the whole block below, which should no include 'self' terms
            {
                r = sqrt(r2);
                
                /* now we compute the actual pair-wise gravity terms */
                tree_pair_gravity_factors(r, r2, mass, h, h_p, ptype, ptype_sec, zeta, zeta_sec, pmass, AGS_kernel_shared_BITFLAG, fac_accel,
#ifdef EVALPOTENTIAL
                                          fac_pot,
#else
                                          fac_pot_unused,
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                                          fac_tidal, fac2_tidal);
#else
                                          fac_tidal_unused, fac2_tidal_unused);
#endif
                
                
#ifdef PMGRID
                tabindex = (int) (asmthfac * r);
                if(tabindex < NTAB && tabindex >= 0)
#endif // PMGRID //
                {
#ifdef PMGRID
                    fac_accel *= shortrange_table[tabindex];
#endif
#ifdef EVALPOTENTIAL
#ifdef PMGRID
                    fac_pot *= shortrange_table_potential[tabindex];
#endif
#ifdef TREE_SHORTRANGE_POT_FROM_FORCE_DIAG
                    { /* plain-kernel pairs only (kernel at max(h, h_p)): adaptive-softening pairs get averaged kernels and zeta terms */
                        double h_g = DMAX(h, h_p); int ags_pair = 0;
#if defined(ADAPTIVE_GRAVSOFT_FORALL)
                        ags_pair = ((1 << ptype) & (ADAPTIVE_GRAVSOFT_FORALL)) || ((ptype_sec >= 0) && ((1 << ptype_sec) & (ADAPTIVE_GRAVSOFT_FORALL)));
#elif defined(ADAPTIVE_GRAVSOFT_FORGAS)
                        ags_pair = (ptype == 0) && (ptype_sec == 0);
#endif
                        if(r < h_g && !ags_pair) {pot_fc_corr += tree_shortrange_pot_from_force(r, mass, h_g, asmthfac) - fac_pot;}
                    }
#endif
                    pot += (fac_pot);
#if defined(GRAVITY_PERIODIC_XY)
                    {double drc[3] = {dr[0], dr[1], dr[2]}, ac[3], pc; ewald_xy_corr(drc, ac, &pc); pot += mass * pc;}
#elif defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC) && !defined(PMGRID)
                    pot += (mass * ewald_pot_corr(dr[0], dr[1], dr[2]));
#endif
#endif
#ifdef GRAVITY_SPHERICAL_SYMMETRY
                    r_target = sqrt(pow(pos[0] - center[0],2) + pow(pos[1] - center[1],2) + pow(pos[2] - center[2],2)); // distance of target point from box center
                    if(r_source < r_target) {dr[0] = center[0] - pos[0]; dr[1] = center[1] - pos[1]; dr[2] = center[2] - pos[2]; fac_accel = mass/pow(DMAX(GRAVITY_SPHERICAL_SYMMETRY,DMAX(r_target,h)),3);} else {fac_accel = 0;}
#endif
                    
                    /* actually add the accelerations, now that we've corrected for the ewald and other terms */
                    acc += fac_accel * dr;
                    
                    
#if defined(SINK_DYNFRICTION_FROMTREE)
                    if( (fac_accel>MIN_REAL_NUMBER) && (ptype==5) && (mass>MIN_REAL_NUMBER) )
                    {
                        double dv2=dv.norm_sq();
                        if((dv2 > MIN_REAL_NUMBER) && (sink_mass > MIN_REAL_NUMBER))
                        {
                            double dv0=sqrt(dv2); Vec3<double> dv_h=dv/dv0;
                            double rdotvhat=dot(dr,dv_h);
                            Vec3<double> b_im=dr-rdotvhat*dv_h; double b_impact=b_im.norm();
                            double a_im=(b_impact*All.cf_atime)*(dv2*All.cf_a2inv)/(All.G*sink_mass), fac_df=fac_accel*b_impact*a_im/(1.+a_im*a_im); // need to convert to fully-physical units to ensure this has the correct dimensions
                            /* this is where we can insert an ad-hoc renormalization to avoid double-counting if we have a genuinely very massive BH (so DF is well-resolved) */
                            {
                                double m_j=m_j_eff_for_df; /* estimate mean mass of the particles in the node */
                                if(sink_mass > 14.251*m_j) {fac_df *= DMIN(1.,DMAX(0.,(-1.+3./log10(sink_mass/m_j))/1.6));} /* approximate correction factor estimated by linhao */
                            }
                            if((m_j_eff_for_df <= MIN_REAL_NUMBER) || (b_impact <= MIN_REAL_NUMBER) || (dv2 <= MIN_REAL_NUMBER)) {fac_df = 0;}
                            /* parallel deflection component: dv = V[distant particle/node] - V[bh], sign here is set to accelerate towards V[ext], as needed */
                            acc += fac_df * dv_h;
                            /* perpendicular deflection component b_im = P[distant particle/node] - P[bh], so positive = accel -towards- P[ext], but this is the residual term (after subtracting the homogeneous term), which points in the opposite direction */
                            double fac_df_p = -fac_df / (b_impact * a_im + MIN_REAL_NUMBER);
                            if(fabs(fac_df_p)<MAX_REAL_NUMBER && isfinite(fac_df_p)) {acc += fac_df_p * b_im;}
                        }
                    }
#endif
                    
                    
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION /* these are the 'correction' terms for variable smoothing lengths (analogous to the ags-zeta terms above). need to adjust for variable ptypes using these */
                    int primary_uses_tidal_criterion=0, secondary_uses_tidal_criterion=0;
                    if(mass > 0 && r2 > 0)
                    {
                        if((1 << ptype) & (ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION)) {primary_uses_tidal_criterion=1;} /* check if the primary particle uses the tidal softening */
                        if((ptype_sec >= 0) && ((1 << ptype_sec) & (ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION))) {secondary_uses_tidal_criterion=1;} /* check if the secondary particle uses the tidal softening */
                        double prefac_tt=0.5, h_touse=h, u_tt=sqrt(r2)/h_touse; // this corresponds to the result of symmetrizing by averaging
#if !defined(ADAPTIVE_GRAVSOFT_SYMMETRIZE_FORCE_BY_AVERAGING)
                        if(h >= h_p) {prefac_tt=1;} else {prefac_tt=1; h_touse=h_p; u_tt=sqrt(r2)/h_touse;} // this corresponds to adopting the MAX criterion for the softening
#endif
                        if(u_tt<1 && prefac_tt>0) {tidal_zeta += prefac_tt * mass * kernel_gravity(u_tt,1./h,1./(h*h*h),0);} // simple sum to calculate this contribution, only from particles inside the kernel of the primary -- this is up here instead of below the if below because it needs to include the 'self' contribution here
                    }
                    if(primary_uses_tidal_criterion || secondary_uses_tidal_criterion) // primary or secondary has associated correction terms here
                    { // now this is correct, but always need to carefully ensure correction terms are only applied in the correct 'direction' if we have a mixed-particle-type pair //
                        double h_touse = DMAX(h, h_p), f_b = -r*fac2_tidal, f_a = (6./r)*fac_tidal; // these will give the correct factors for the correction terms below, automatically symmetrized appropriately based on the same symmetry rules we use to define the tidal tensor itself in the first place
                        if(r < h_touse)
                        {
                            double dwk,wk,f_a_corr; u=r/h_touse; kernel_main(u,1.,1.,&wk,&dwk,0); // gather the remaining kernel terms (note these derivatives come from the laplacian and its derivative, so can be reconstructed from our usual wk and dwk terms //
                            f_a_corr = 4.*M_PI*mass * (dwk - (2./u)*wk) / (h_touse*h_touse*h_touse*h_touse); // default to symmetrize by taking the maximum, here
#if defined(ADAPTIVE_GRAVSOFT_SYMMETRIZE_FORCE_BY_AVERAGING)
                            if(h<h_p) {h_touse=h;} else {h_touse=h_p;}
                            u=r/h_touse; kernel_main(u,1.,1.,&wk,&dwk,0);
                            f_a_corr = 0.5 * (f_a_corr + 4.*M_PI*mass * (dwk - (2./u)*wk) / pow(h_touse,4)); // symmetrize by averaging since thats what we did above
#endif
                            f_a += f_a_corr; // add this to the relevant function to use below
                        }
                        int ki,kj,kk; double acc_corr_zeta[3]={0}; Vec3<double> rh = dr / r;
                        for(kk=0;kk<3;kk++)
                        {
                            for(ki=0;ki<3;ki++)
                            {
                                for(kj=0;kj<3;kj++)
                                {
                                    double q0=rh[ki]*rh[kj]*rh[kk], fb_rh_add=0; /* first compute di dj dk [phi_kernel] -- this is generic */
                                    if(ki==kj) {fb_rh_add+=rh[kk];} /* these are the delta_ij terms */
                                    if(ki==kk) {fb_rh_add+=rh[kj];}
                                    if(kj==kk) {fb_rh_add+=rh[ki];}
                                    double qfun = f_a * q0 + f_b * (-3.*q0 + fb_rh_add); /* now double-dot this properly to get the sum we need - note only here need the combination of TT and zeta terms */
                                    acc_corr_zeta[kk] += primary_uses_tidal_criterion * i_zeta_tidal_tensorps_prevstep[ki][kj] * qfun; // only non-zero here if primary is a tidal-softening-active particle
                                    acc_corr_zeta[kk] += secondary_uses_tidal_criterion * j_zeta_tidal_tensorps_prevstep[ki][kj] * qfun; // only non-zero here if secondary is a tidal-softening-active particle
                                }
                            }
                        }
                        acc[0]+=acc_corr_zeta[0]; acc[1]+=acc_corr_zeta[1]; acc[2]+=acc_corr_zeta[2]; // final assignment
                    }
#endif
                    
                    
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                    /* tidal_tensorps[][] = Matrix of second derivatives of grav. potential, symmetric:
                     |Txx Txy Txz|   |tidal_tensorps[0][0] tidal_tensorps[0][1] tidal_tensorps[0][2]|
                     |Tyx Tyy Tyz| = |tidal_tensorps[1][0] tidal_tensorps[1][1] tidal_tensorps[1][2]|
                     |Tzx Tzy Tzz|   |tidal_tensorps[2][0] tidal_tensorps[2][1] tidal_tensorps[2][2]|  */
#ifdef GRAVITY_SPHERICAL_SYMMETRY
                    if(r_source < r_target) {fac2_tidal = 3 * mass / pow(DMAX(GRAVITY_SPHERICAL_SYMMETRY,DMAX(r_target,h)),5);} else {fac2_tidal = 0;}
#endif
#ifdef PMGRID
                    tidal_tensorps[0][0] += ((-fac_tidal + dr[0] * dr[0] * fac2_tidal) * shortrange_table[tabindex]) +
                    dr[0] * dr[0] * fac2_tidal / 3.0 * shortrange_table_tidal[tabindex];
                    tidal_tensorps[0][1] += ((dr[0] * dr[1] * fac2_tidal) * shortrange_table[tabindex]) +
                    dr[0] * dr[1] * fac2_tidal / 3.0 * shortrange_table_tidal[tabindex];
                    tidal_tensorps[0][2] += ((dr[0] * dr[2] * fac2_tidal) * shortrange_table[tabindex]) +
                    dr[0] * dr[2] * fac2_tidal / 3.0 * shortrange_table_tidal[tabindex];
                    tidal_tensorps[1][1] += ((-fac_tidal + dr[1] * dr[1] * fac2_tidal) * shortrange_table[tabindex]) +
                    dr[1] * dr[1] * fac2_tidal / 3.0 * shortrange_table_tidal[tabindex];
                    tidal_tensorps[1][2] += ((dr[1] * dr[2] * fac2_tidal) * shortrange_table[tabindex]) +
                    dr[1] * dr[2] * fac2_tidal / 3.0 * shortrange_table_tidal[tabindex];
                    tidal_tensorps[2][2] += ((-fac_tidal + dr[2] * dr[2] * fac2_tidal) * shortrange_table[tabindex]) +
                    dr[2] * dr[2] * fac2_tidal / 3.0 * shortrange_table_tidal[tabindex];
#else
                    tidal_tensorps[0][0] += (-fac_tidal + dr[0] * dr[0] * fac2_tidal);
                    tidal_tensorps[0][1] += (dr[0] * dr[1] * fac2_tidal);
                    tidal_tensorps[0][2] += (dr[0] * dr[2] * fac2_tidal);
                    tidal_tensorps[1][1] += (-fac_tidal + dr[1] * dr[1] * fac2_tidal);
                    tidal_tensorps[1][2] += (dr[1] * dr[2] * fac2_tidal);
                    tidal_tensorps[2][2] += (-fac_tidal + dr[2] * dr[2] * fac2_tidal);
#endif
#endif // COMPUTE_TIDAL_TENSOR_IN_GRAVTREE //
#ifdef COMPUTE_JERK_IN_GRAVTREE
#ifndef ADAPTIVE_TREEFORCE_UPDATE // we want the jerk if we're doing lazy force updates
                    if(ptype > 0)
#endif
                    {
                        double dv_dot_dr = dot(dv, dr);
                        jerk += fac_accel * dv - dv_dot_dr * fac2_tidal * dr;
                    }
#endif
                } // closes TABINDEX<NTAB
                
                ninteractions++;
                
#ifdef SINK_SEED_FROM_LOCALGAS_TOTALMENCCRITERIA
                if(r < r_for_total_menclosed) {m_enc_in_rcrit += mass;}
#endif
#ifdef COUNT_MASS_IN_GRAVTREE
                tree_mass += mass;
#endif
#if defined(RT_USE_TREECOL_FOR_NH) && !defined(RT_TREECOL_SHIELDINGLENGTH)
#ifdef TREE_RADIATION_WRAPS_WITHOUT_GRAVITY
                if((colmass[TREECOL_GAS]>0) && (r2_rad < r2)) /* nearer through the periodic wrap: same column, at the nearest-image separation */
                {
                    double r_col = sqrt(r2_rad), h_col = DMAX(h, h_p), fac_col = 1./r2_rad;
                    if(r_col < h_col) {double h_col_inv = 1./h_col; fac_col = r_col * kernel_gravity(r_col*h_col_inv, h_col_inv, h_col_inv*h_col_inv*h_col_inv, 1);}
                    int bin = treecol_angular_bin(dr_rad[0], dr_rad[1], dr_rad[2]), ks;
                    for(ks=0; ks<TREECOL_NSPECIES; ks++) {treecol_angular_bins[ks][bin] += fac_col*colmass[ks] / angular_bin_size;}
                }
                else
#endif
                if(colmass[TREECOL_GAS]>0)
                {
                    int bin = treecol_angular_bin(dr[0], dr[1], dr[2]), ks;
                    for(ks=0; ks<TREECOL_NSPECIES; ks++) {treecol_angular_bins[ks][bin] += fac_accel*colmass[ks]*r / (angular_bin_size*mass);} // in our binning scheme, we stretch the gas mass over a patch  of the sphere located at radius r subtending solid angle equal to the bin size - thus the area is r^2 * angular_bin_size, so sigma = m/(r^2 * angular bin size) = fac_accel/r / angular bin size. Factor of gasmass / mass corrects the gravitational mass to the gas mass
                }
#endif
#ifdef RT_TREECOL_SHIELDINGLENGTH
#ifdef TREE_RADIATION_WRAPS_WITHOUT_GRAVITY
                const Vec3<double> &dr_col = dr_rad; const double r2_col = r2_rad, r_col = sqrt(r2_rad);
#else
                const Vec3<double> &dr_col = dr; const double r2_col = r2, r_col = r;
#endif
                if(colmass[TREECOL_GAS] > 0 && r_col > 0 && r_col < All.ShieldingLength / All.cf_atime) /* physical shielding length in comoving coords */
                {
                    int iheal = treecol_angular_bin(dr_col[0], dr_col[1], dr_col[2]), ks;
                    double fac_col = 1./r2_col, h_col = DMAX(h, h_p); /* gravity-softened 1/r^2 inside h, as the upstream column above */
                    if(r_col < h_col) {double h_col_inv = 1./h_col; fac_col = r_col * kernel_gravity(r_col*h_col_inv, h_col_inv, h_col_inv*h_col_inv*h_col_inv, 1);}
                    double area = (4.0*M_PI / NPIX) / fac_col;
                    for(ks=0; ks<TREECOL_NSPECIES; ks++) {treecol_angular_bins[ks][iheal] += colmass[ks] / area;}
#ifdef TREE_RAY
                    /* absorber deposit: same Sigma contribution, binned by COM distance */
                    {int is_col = iheal*TREE_RAY_NSHELL + TREERAY_SHELL_OF(r2_col);
                     treeray_shell_col[is_col] += colmass[TREECOL_DUST] / area; /* per-cell DGR-weighted (solar units), as the TreeCol dust column */
#ifdef TREE_RAY_PI
                     treeray_shell_nh[is_col] += nh_m / area;
#ifdef TREERAY_PI_HE
                     treeray_shell_hei[is_col]  += hei_m / area;
                     treeray_shell_heii[is_col] += heii_m / area;
#endif
#endif
                    }
#endif
                }
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
                /* pixel fluxes are erg/s per code_len^2 */
                const double uv_lum = (mass_stellarlum[RT_FREQ_BIN_FUV_6_8EV] + mass_stellarlum[RT_FREQ_BIN_PHOTOELECTRIC]) * RESOLVEDISM_STELLAR_LUM_TO_CGS; /* 6-13.6 eV */
                const double lw_lum = mass_stellarlum[RT_FREQ_BIN_LYMAN_WERNER] * RESOLVEDISM_STELLAR_LUM_TO_CGS;
#ifdef RT_NUV
#ifdef GALSF_RESOLVEDISM_RADIATION_BANDS_DISJOINT
                const double nuv_lum = DMAX(0., mass_stellarlum[RT_FREQ_BIN_NUV] - mass_stellarlum[RT_FREQ_BIN_FUV_6_8EV]) * RESOLVEDISM_STELLAR_LUM_TO_CGS; /* 3.4-6 eV: 6-8 eV is in uv_lum */
#else
                const double nuv_lum = mass_stellarlum[RT_FREQ_BIN_NUV] * RESOLVEDISM_STELLAR_LUM_TO_CGS;
#endif
#endif
#ifdef RT_OPTICAL_NIR
                const double opt_lum = mass_stellarlum[RT_FREQ_BIN_OPTICAL_NIR] * RESOLVEDISM_STELLAR_LUM_TO_CGS;
#endif
#if defined(GALSF_RESOLVEDISM_G0_VARIABLE) && defined(GALSF_RESOLVEDISM_ISOLATED_FB_TEST)
                if(r2_col > 0) {
                    if(g0dbg_node) { if(uv_lum > 0) {G0DBG_fluxN += uv_lum/r2_col; G0DBG_nN++;} else {G0DBG_nNzero++;} }
                    else if(uv_lum > 0) {G0DBG_fluxP += uv_lum/r2_col;}

                }
#endif
                if((uv_lum > 0 || lw_lum > 0
#ifdef TREE_RAY_PI
                    || ion_lum > 0 /* ion-only sources must open the deposit gate (fixed-Q PI test, 2026-07-14) */
#endif
                    ) && g0_flux_r2 > 0)
                {
                    long iheal;
                    double vec_hp[3] = {g0_flux_dx, g0_flux_dy, g0_flux_dz};
                    vec2pix_ring(NSIDE, vec_hp, &iheal);
                    /* BUGFIX 2026-07-13: FLOOR the flux dilution radius at the target's
                     * Plummer-equivalent softening (in-file convention, cf. r2soft above:
                     * KERNEL_FAC_FROM_FORCESOFT_TO_PLUMMER * soft ~ H_kernel/2.8 ~ 0.7x the
                     * interparticle spacing for adaptive gas softening). A source EXACTLY
                     * coincident with a cell (odd-N lattice ICs place a cell at the star
                     * position; roundoff separation r2~1e-25) otherwise receives F = L/r2
                     * ~ 1e63 -> photoionization rate ~1e12 s^-1 -> SGCHEM DVODE code-100
                     * fatal. Pure floor (DMAX): bit-identical for every source further than
                     * the floor; caps only sub-resolution separations at the physical
                     * "source inside the cell" flux. */
                    double r2_flux = g0_flux_r2;
                    {double r_floor = KERNEL_FAC_FROM_FORCESOFT_TO_PLUMMER * soft; if(r2_flux < r_floor*r_floor) {r2_flux = r_floor*r_floor;}}
                    double inv_r2 = 1.0 / r2_flux;
#ifdef TREE_RAY
                    /* source deposit: exact 1/r^2 dilution at lum-centroid distance;
                     * only the attenuation ordering is shell-binned. Direct (unattenuated)
                     * treecol_*_flux arrays stay zero under TREE_RAY — the post-walk
                     * sweep in gravtree.cc writes the attenuated CellP fluxes. */
                    {int is_tr = iheal*TREE_RAY_NSHELL + TREERAY_SHELL_OF(r2_flux); /* bin at the floored radius (2026-07-13) */
                     treeray_shell_uv[is_tr] += uv_lum * inv_r2;
                     treeray_shell_lw[is_tr] += lw_lum * inv_r2;
#ifdef TREE_RAY_PI
                     /* ion band(s): split the total by the global blackbody fractions.
                      * NOTE an ionizing star always has FUV>0, so riding the uv/lw
                      * deposit gate + lum-centroid geometry is safe (no ion-only nodes). */
                     {int b_tr; for(b_tr=0;b_tr<N_TRPI_BANDS;b_tr++) {
                         treeray_shell_ion[(b_tr*NPIX + iheal)*TREE_RAY_NSHELL + (is_tr % TREE_RAY_NSHELL)] += ion_lum * TRPI_lumfrac[b_tr] * inv_r2;}}
#endif
#ifdef GALSF_RESOLVEDISM_NUV_VARIABLE
                     treeray_shell_nuv[is_tr] += nuv_lum * inv_r2;
#endif
#ifdef GALSF_RESOLVEDISM_OPT_VARIABLE
                     treeray_shell_opt[is_tr] += opt_lum * inv_r2;
#endif
                    }
#else
                    treecol_UV_flux[iheal] += uv_lum * inv_r2;
                    treecol_LW_flux[iheal] += lw_lum * inv_r2;
#ifdef GALSF_RESOLVEDISM_NUV_VARIABLE
                    treecol_NUV_flux[iheal] += nuv_lum * inv_r2;
#endif
#ifdef GALSF_RESOLVEDISM_CELL_FLUX_6_8EV_TOTAL
                    treecol_F68_flux += mass_stellarlum[RT_FREQ_BIN_FUV_6_8EV] * RESOLVEDISM_STELLAR_LUM_TO_CGS * inv_r2;
#endif
#ifdef GALSF_RESOLVEDISM_OPT_VARIABLE
                    treecol_OPT_flux[iheal] += opt_lum * inv_r2;
#endif
#endif /* TREE_RAY */
                }
#endif
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
                if(ptype==0 && r>0 && cr_injection>0 && All.Time>All.TimeBegin)
                {
                    double kappa_0 = All.CosmicRay_Subgrid_Kappa_0, vst_0 = All.CosmicRay_Subgrid_Vstream_0; // in code units
                    double r_phys = sqrt(r*r + soft*soft/4.) * All.cf_atime, t_max = DMIN(1., evaluate_time_since_t_initial_in_Gyr(All.TimeBegin))/UNIT_TIME_IN_GYR; // make sure we're working in physical code units, and assign max time to formation at begin time, and include very crude 'softening' term here to prevent divergennce as r->0: for our default parameters can't be too large here or we get unphysically large CR halos compared to reality, b/c of large effective streaming terms
                    double r_max = 0.5*t_max*vst_0 * (1. + sqrt(1. + 16.*kappa_0/(vst_0*vst_0*t_max))); // maximum stream distance
#ifdef PMGRID
                    r_max = DMIN(r_max , 0.5*rcut*All.cf_atime); // truncate before reach the boundary of the grid to avoid numerical errors there
#endif
                    double fac_cr_distance = 1./(4.*M_PI*r_phys*(kappa_0 + vst_0*r_phys)) * exp(-DMIN(r_phys*r_phys/(1.e-6*r_phys*r_phys+r_max*r_max),50.));
                    if(fac_cr_distance>0) {SubGrid_CosmicRayEnergyDensity += fac_cr_distance * cr_injection / All.cf_a3inv;} // convert to appropriate code units for an energy density or pressure
                }
#endif
#ifdef RT_USE_GRAVTREE
                if(valid_gas_particle_for_rt)    /* we have a (valid) gas particle as target */
                {
                    r2 = d_stellarlum.norm_sq(); r = sqrt(r2); double fac_rt;
                    if(r >= soft) {fac_rt=1./(r2*r);} else {double h_inv_rt=1./soft, h3_inv_rt=h_inv_rt*h_inv_rt*h_inv_rt, u_rt=r*h_inv_rt; fac_rt=kernel_gravity(u_rt,h_inv_rt,h3_inv_rt,1);}
                    if((soft>r)&&(soft>0)) fac_rt *= (r2/(soft*soft)); // don't allow cross-section > r2
                    double fac_intensity; fac_intensity = fac_rt * r * All.cf_a2inv / (4.*M_PI); // ~L/(4pi*r^2), in -physical- units, since L is physical
#if defined(RT_USE_GRAVTREE_SAVE_RAD_ENERGY)
                    {int kf; for(kf=0;kf<N_RT_FREQ_BINS;kf++) {Rad_E_gamma[kf] += fac_intensity * mass_stellarlum[kf];}}
#endif
#ifdef CHIMES_STELLAR_FLUXES
                    int chimes_k; double chimes_fac = fac_intensity / (UNIT_LENGTH_IN_CGS*UNIT_LENGTH_IN_CGS);  // 1/(4 * pi * r^2), in cm^-2
                    for (chimes_k = 0; chimes_k < CHIMES_LOCAL_UV_NBINS; chimes_k++)
                    {
                        chimes_flux_G0[chimes_k] += chimes_fac * chimes_mass_stellarlum_G0[chimes_k];   // Habing flux units
                        chimes_flux_ion[chimes_k] += chimes_fac * chimes_mass_stellarlum_ion[chimes_k]; // cm^-2 s^-1
                    }
#endif
#ifdef GALSF_FB_FIRE_RT_LONGRANGE
                    incident_flux_uv += fac_intensity * mass_stellarlum[RT_FREQ_BIN_FIRE_UV];// * shortrange_table[tabindex];
                    if((mass_stellarlum[RT_FREQ_BIN_FIRE_IR]<mass_stellarlum[RT_FREQ_BIN_FIRE_UV])&&(mass_stellarlum[RT_FREQ_BIN_FIRE_IR]>0)) // if this -isn't- satisfied, no chance you are optically thin to EUV //
                    {
                        // here, use ratio and linear scaling of escape with tau to correct to the escape fraction for the correspondingly higher EUV kappa: factor ~2000 here comes from the ratio of (kappa_euv/kappa_uv)
                        incident_flux_euv += fac_intensity * mass_stellarlum[RT_FREQ_BIN_FIRE_UV] * (All.PhotonMomentum_fUV + (1-All.PhotonMomentum_fUV) *
                                                                                                     ((mass_stellarlum[RT_FREQ_BIN_FIRE_UV] + mass_stellarlum[RT_FREQ_BIN_FIRE_IR]) /
                                                                                                      (mass_stellarlum[RT_FREQ_BIN_FIRE_UV] + 2042.6*mass_stellarlum[RT_FREQ_BIN_FIRE_IR])));
                    } else {
                        // here, just enforce a minimum escape fraction //
                        double m_lum_total = 0; int ks_q; for(ks_q=0;ks_q<N_RT_FREQ_BINS;ks_q++) {m_lum_total += mass_stellarlum[ks_q];}
                        incident_flux_euv += All.PhotonMomentum_fUV * fac_intensity * m_lum_total;
                    }
                    // don't multiply by shortrange_table since that is to prevent 2x-counting by PMgrid (which never happens here) //
#endif
#ifdef SINK_PHOTONMOMENTUM
#if defined(RT_USE_GRAVTREE_SAVE_RAD_ENERGY)
                    Rad_E_gamma[RT_FREQ_BIN_FIRE_IR] += fac_intensity * mass_sinklumwt_forradfb;
#endif
#ifdef SINK_COMPTON_HEATING
                    incident_flux_agn += fac_intensity * mass_sinklumwt_forradfb; // L/(4pi*r*r) analog
#endif
#endif
                    
#ifdef RT_OTVET
                    /* use the information we have here from the gravity tree (optically thin incident fluxes) to estimate the Eddington tensor */
                    if(r>0)
                    {
                        double fac_otvet_sum=0; int kf_rt;
                        for(kf_rt=0;kf_rt<N_RT_FREQ_BINS;kf_rt++)
                        {
                            fac_otvet_sum = mass_stellarlum[kf_rt];
                            fac_otvet_sum *= fac_rt / (1.e-37 + r); // units are not important, since ET will be dimensionless, but final ET should scale as ~luminosity/r^2
                            RT_ET[kf_rt] += fac_otvet_sum * outer_product(d_stellarlum);
                        }
                    }
                    
#endif
                    
#ifdef RT_LEBRON /* now we couple radiation pressure [single-scattering] terms within this module */
#ifdef GALSF_FB_FIRE_RT_LONGRANGE /* we only allow the momentum to couple over some distance to prevent bad approximations when the distance between points here is enormous */
                    if(r*UNIT_LENGTH_IN_KPC*All.cf_atime > 50.) {fac_rt=0;}
#endif
                    int kf_rt; double lum_force_fac=0;
#if defined(RT_USE_GRAVTREE_SAVE_RAD_FLUX) /* save the fluxes for use below, where we will calculate their RP normally */
                    double fac_flux = -fac_rt * All.cf_a2inv / (4.*M_PI); // ~L/(4pi*r^3), in -physical- units (except for last r, cancelled by dx_stellum), since L is physical
                    for(kf_rt=0;kf_rt<N_RT_FREQ_BINS;kf_rt++) {Rad_Flux[kf_rt] += mass_stellarlum[kf_rt]*fac_flux*d_stellarlum;}
#else /* simply apply an on-the-spot approximation and do the absorption and RP force now */
                    for(kf_rt=0;kf_rt<N_RT_FREQ_BINS;kf_rt++) {lum_force_fac += mass_stellarlum[kf_rt] * fac_stellum[kf_rt];} // add directly to forces. appropriate normalization (and sign) in 'fac_stellum'
#endif
#ifdef SINK_PHOTONMOMENTUM /* divide out PhotoMom_coupled_frac here b/c we have our own SINK_Rad_Mom factor, and don't want to double-count */
#if defined(RT_USE_GRAVTREE_SAVE_RAD_FLUX)
                    Rad_Flux[RT_FREQ_BIN_FIRE_IR] += mass_sinklumwt_forradfb*fac_flux*d_stellarlum;
#elif !defined(RT_DISABLE_RAD_PRESSURE)
                    lum_force_fac += (All.Sink_Rad_MomentumFactor / (MIN_REAL_NUMBER + All.PhotonMomentum_Coupled_Fraction)) * mass_sinklumwt_forradfb * fac_stellum[N_RT_FREQ_BINS-1];
#endif
#endif
                    if(lum_force_fac>0) {acc += (fac_rt*lum_force_fac) * d_stellarlum;}
#endif
                } // closes if(valid_gas_particle_for_rt)
                
#endif // RT_USE_GRAVTREE
                
                
#ifdef DM_SCALARFIELD_SCREENING
                if(ptype != 0)    /* we have a dark matter particle as target */
                {
                    GRAVITY_NEAREST_XYZ(d_dm[0],d_dm[1],d_dm[2],-1);
                    r2 = d_dm.norm_sq();
                    r = sqrt(r2); double fac_dmsf, h_inv_dmsf, h3inv_dmsf, u_dmsf;
                    if(r >= h) {fac_dmsf = mass_dm / (r2 * r);} else {
                        h_inv_dmsf = 1.0 / h; h3inv_dmsf = h_inv_dmsf * h_inv_dmsf * h_inv_dmsf; u_dmsf = r * h_inv_dmsf;
                        fac_dmsf = mass_dm * kernel_gravity(u_dmsf, h_inv_dmsf, h3inv_dmsf, 1);
                    }
                    /* assemble force with strength, screening length, and target charge.  */
                    fac_dmsf *= All.ScalarBeta * (1 + r / All.ScalarScreeningLength) * exp(-r / All.ScalarScreeningLength);
#ifdef PMGRID
                    tabindex = (int) (asmthfac * r);
                    if(tabindex < NTAB && tabindex >= 0)
#endif
                    {
#ifdef PMGRID
                        fac_dmsf *= shortrange_table[tabindex];
#endif
                        acc += fac_dmsf * d_dm;
                    }
                } // closes if(ptype != 0)
#endif // DM_SCALARFIELD_SCREENING //
                
            } // closes (if((r2 > 0) && (mass > 0))) check
            
            
            /* advance for used nodes: note this used to be above, now handled down here so we can use the 'no/nop' structures above.
               The cost counters are shared by all threads' walks: atomic, or concurrent increments are lost and the
               next domain decomposition depends on thread timing. */
            if(no < maxPart) {
                if(TakeLevel >= 0) {
#ifdef _OPENMP
#pragma omp atomic
#endif
                    P[no].GravCost[TakeLevel] += 1.0f;} /* node was used */
                no = Nextnode[no];
            } else {
                if(TakeLevel >= 0) {
#ifdef _OPENMP
#pragma omp atomic
#endif
                    nop->GravCost += 1.0;}
                no = nop->u.d.sibling;
            }
            
        } // closes inner (while(no>=0)) check
        if(mode == 1)
        {
            listindex++;
            if(listindex < NODELISTLENGTH)
            {
                no = GravDataGet[target].NodeList[listindex];
                if(no >= 0)
                {
                    nodesinlist++;
                    no = Nodes[no].u.d.nextnode;    /* open it */
                }
            }
        } // closes (mode == 1) check
    } // closes outer (while(no>=0)) check
    
    
    /* store result at the proper place */
    if(mode == 0)
    {
        P[target].GravAccel = acc;
#ifdef RT_USE_TREECOL_FOR_NH
#ifdef RT_TREECOL_GAS_TARGETS_ONLY
        if(P[target].Type == 0)
#endif
        {int ks, k; for(ks=0; ks<TREECOL_NSPECIES; ks++) {for(k=0; k < RT_USE_TREECOL_FOR_NH; k++) {TREECOL_BINS(target)[ks][k] = treecol_angular_bins[ks][k];}}}
#endif
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
        if(P[target].Type == 0) {int kp; for(kp=0; kp<NPIX; kp++) {CellP[target].UV_flux[kp] = treecol_UV_flux[kp]; CellP[target].LW_flux[kp] = treecol_LW_flux[kp];
#ifdef GALSF_RESOLVEDISM_NUV_VARIABLE
            CellP[target].NUV_flux[kp] = treecol_NUV_flux[kp];
#endif
#ifdef GALSF_RESOLVEDISM_CELL_FLUX_6_8EV_TOTAL
            CellP[target].F68_flux_tot = treecol_F68_flux;
#endif
#ifdef GALSF_RESOLVEDISM_OPT_VARIABLE
            CellP[target].OPT_flux[kp] = treecol_OPT_flux[kp];
#endif
        }}
#ifdef TREE_RAY
        if(P[target].Type == 0) {int ks; for(ks=0; ks<NPIX*TREE_RAY_NSHELL; ks++) {
            CellP[target].TreeRay_ShellUV[ks] = treeray_shell_uv[ks];
            CellP[target].TreeRay_ShellLW[ks] = treeray_shell_lw[ks];
#ifdef GALSF_RESOLVEDISM_NUV_VARIABLE
            CellP[target].TreeRay_ShellNUV[ks] = treeray_shell_nuv[ks];
#endif
#ifdef GALSF_RESOLVEDISM_OPT_VARIABLE
            CellP[target].TreeRay_ShellOPT[ks] = treeray_shell_opt[ks];
#endif
            CellP[target].TreeRay_ShellCol[ks] = treeray_shell_col[ks];
        }}
#ifdef TREE_RAY_PI
        if(P[target].Type == 0) {int ks2;
            for(ks2=0; ks2<N_TRPI_BANDS*NPIX*TREE_RAY_NSHELL; ks2++) {CellP[target].TreeRay_ShellIon[ks2] = treeray_shell_ion[ks2];}
            for(ks2=0; ks2<NPIX*TREE_RAY_NSHELL; ks2++) {CellP[target].TreeRay_ShellNH[ks2] = treeray_shell_nh[ks2];
#ifdef TREERAY_PI_HE
                CellP[target].TreeRay_ShellHeI[ks2] = treeray_shell_hei[ks2];
                CellP[target].TreeRay_ShellHeII[ks2] = treeray_shell_heii[ks2];
#endif
            }}
#endif
#endif
#endif
#ifdef COUNT_MASS_IN_GRAVTREE
        P[target].TreeMass = tree_mass;
#endif
#ifdef RT_OTVET
        if(valid_gas_particle_for_rt) {int k; for(k=0;k<N_RT_FREQ_BINS;k++) {CellP[target].ET[k] = RT_ET[k];}} else {if(P[target].Type==0) {int k; for(k=0;k<N_RT_FREQ_BINS;k++) {CellP[target].ET[k] = {};}}}
#endif
#ifdef GALSF_FB_FIRE_RT_LONGRANGE
        if(valid_gas_particle_for_rt) {CellP[target].Rad_Flux_UV = incident_flux_uv;}
        if(valid_gas_particle_for_rt) {CellP[target].Rad_Flux_EUV = incident_flux_euv;}
#endif
#ifdef CHIMES_STELLAR_FLUXES
        if(valid_gas_particle_for_rt)
        {
            int kc; for (kc = 0; kc < CHIMES_LOCAL_UV_NBINS; kc++) {CellP[target].Chimes_G0[kc] = chimes_flux_G0[kc]; CellP[target].Chimes_fluxPhotIon[kc] = chimes_flux_ion[kc];}
        }
#endif
#ifdef SINK_SEED_FROM_LOCALGAS_TOTALMENCCRITERIA
        P[target].MencInRcrit = m_enc_in_rcrit;
#endif
#ifdef SINK_COMPTON_HEATING
        if(valid_gas_particle_for_rt) {CellP[target].Rad_Flux_AGN = incident_flux_agn;}
#endif
#if defined(COSMIC_RAY_SUBGRID_LEBRON)
        if(P[target].Type==0) {CellP[target].SubGrid_CosmicRayEnergyDensity = SubGrid_CosmicRayEnergyDensity;}
#endif
#if defined(RT_USE_GRAVTREE_SAVE_RAD_ENERGY)
        if(valid_gas_particle_for_rt) {int kf; for(kf=0;kf<N_RT_FREQ_BINS;kf++) {CellP[target].Rad_E_gamma[kf] = Rad_E_gamma[kf];}}
#endif
#if defined(RT_USE_GRAVTREE_SAVE_RAD_FLUX)
        if(valid_gas_particle_for_rt) {int kf; for(kf=0;kf<N_RT_FREQ_BINS;kf++) {CellP[target].Rad_Flux[kf] = Rad_Flux[kf];}}
#endif
#ifdef EVALPOTENTIAL
        P[target].Potential = pot;
#endif
#ifdef TREE_SHORTRANGE_POT_FROM_FORCE_DIAG
        P[target].TreePotForceCorr = pot_fc_corr;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
        P[target].tidal_tensorps = tidal_tensorps;
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
        P[target].tidal_zeta = tidal_zeta;
#endif
#endif
#ifdef COMPUTE_JERK_IN_GRAVTREE
        P[target].GravJerk = jerk;
#endif
#ifdef SINK_CALC_DISTANCES
        P[target].Min_Distance_to_Sink = sqrt( Min_Distance_to_Sink2 );
        P[target].Min_xyz_to_Sink = Min_xyz_to_Sink;   /* remember, dr = x_SINK - myx */
#ifdef SPECIAL_POINT_MOTION
        {
            P[target].vel_of_nearest_special = vel_of_nearest_special;
            P[target].acc_of_nearest_special = acc_of_nearest_special;
#ifdef SPECIAL_POINT_WEIGHTED_MOTION
            P[target].weight_sum_for_special_point_smoothing = weight_sum_for_special_point_smoothing; /* weighted sum needed */
#endif
        }
#endif
#ifdef SINK_APPROACH_TIME_TRACKED
        P[target].Min_Sink_Approach_Time = sqrt(Min_Sink_Approach_Time);
        P[target].Min_Sink_Freefall_time = sqrt(sqrt(Min_Sink_Freefall_time)/All.G);
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
        P[target].Min_Sink_FeedbackTime = sqrt(Min_Sink_FeedbackTime);
#endif
#endif
#endif // SINK_CALC_DISTANCES
    }
    else
    {
        GravDataResult[target].Acc = acc;
#ifdef COUNT_MASS_IN_GRAVTREE
        GravDataResult[target].TreeMass = tree_mass;
#endif
#ifdef RT_USE_TREECOL_FOR_NH
        {int ks, k; for(ks=0; ks<TREECOL_NSPECIES; ks++) {for(k=0;k<RT_USE_TREECOL_FOR_NH;k++) {GravDataResult[target].ColumnDensityBins[ks][k] = treecol_angular_bins[ks][k];}}}
#endif
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
        {int kp; for(kp=0; kp<NPIX; kp++) {GravDataResult[target].UV_flux[kp] = treecol_UV_flux[kp]; GravDataResult[target].LW_flux[kp] = treecol_LW_flux[kp];
#ifdef GALSF_RESOLVEDISM_NUV_VARIABLE
            GravDataResult[target].NUV_flux[kp] = treecol_NUV_flux[kp];
#endif
#ifdef GALSF_RESOLVEDISM_CELL_FLUX_6_8EV_TOTAL
            GravDataResult[target].F68_flux_tot = treecol_F68_flux;
#endif
#ifdef GALSF_RESOLVEDISM_OPT_VARIABLE
            GravDataResult[target].OPT_flux[kp] = treecol_OPT_flux[kp];
#endif
        }}
#ifdef TREE_RAY
        {int ks; for(ks=0; ks<NPIX*TREE_RAY_NSHELL; ks++) {
            GravDataResult[target].TreeRay_ShellUV[ks] = treeray_shell_uv[ks];
            GravDataResult[target].TreeRay_ShellLW[ks] = treeray_shell_lw[ks];
#ifdef GALSF_RESOLVEDISM_NUV_VARIABLE
            GravDataResult[target].TreeRay_ShellNUV[ks] = treeray_shell_nuv[ks];
#endif
#ifdef GALSF_RESOLVEDISM_OPT_VARIABLE
            GravDataResult[target].TreeRay_ShellOPT[ks] = treeray_shell_opt[ks];
#endif
            GravDataResult[target].TreeRay_ShellCol[ks] = treeray_shell_col[ks];
        }}
#ifdef TREE_RAY_PI
        {int ks2;
            for(ks2=0; ks2<N_TRPI_BANDS*NPIX*TREE_RAY_NSHELL; ks2++) {GravDataResult[target].TreeRay_ShellIon[ks2] = treeray_shell_ion[ks2];}
            for(ks2=0; ks2<NPIX*TREE_RAY_NSHELL; ks2++) {GravDataResult[target].TreeRay_ShellNH[ks2] = treeray_shell_nh[ks2];
#ifdef TREERAY_PI_HE
                GravDataResult[target].TreeRay_ShellHeI[ks2] = treeray_shell_hei[ks2];
                GravDataResult[target].TreeRay_ShellHeII[ks2] = treeray_shell_heii[ks2];
#endif
            }}
#endif
#endif
#endif
#ifdef RT_OTVET
        {int k; for(k=0;k<N_RT_FREQ_BINS;k++) {GravDataResult[target].ET[k] = RT_ET[k];}}
#endif
#ifdef GALSF_FB_FIRE_RT_LONGRANGE
        GravDataResult[target].Rad_Flux_UV = incident_flux_uv;
        GravDataResult[target].Rad_Flux_EUV = incident_flux_euv;
#endif
#ifdef CHIMES_STELLAR_FLUXES
        int kc; for (kc = 0; kc < CHIMES_LOCAL_UV_NBINS; kc++) {GravDataResult[target].Chimes_G0[kc] = chimes_flux_G0[kc]; GravDataResult[target].Chimes_fluxPhotIon[kc] = chimes_flux_ion[kc];}
#endif
#ifdef SINK_SEED_FROM_LOCALGAS_TOTALMENCCRITERIA
        GravDataResult[target].MencInRcrit = m_enc_in_rcrit;
#endif
#ifdef SINK_COMPTON_HEATING
        GravDataResult[target].Rad_Flux_AGN = incident_flux_agn;
#endif
#if defined(COSMIC_RAY_SUBGRID_LEBRON)
        GravDataResult[target].SubGrid_CosmicRayEnergyDensity = SubGrid_CosmicRayEnergyDensity;
#endif
#if defined(RT_USE_GRAVTREE_SAVE_RAD_ENERGY)
        {int kf; for(kf=0;kf<N_RT_FREQ_BINS;kf++) {GravDataResult[target].Rad_E_gamma[kf] = Rad_E_gamma[kf];}}
#endif
#if defined(RT_USE_GRAVTREE_SAVE_RAD_FLUX)
        {int kf; for(kf=0;kf<N_RT_FREQ_BINS;kf++) {GravDataResult[target].Rad_Flux[kf] = Rad_Flux[kf];}}
#endif
#ifdef EVALPOTENTIAL
        GravDataResult[target].Potential = pot;
#endif
#ifdef TREE_SHORTRANGE_POT_FROM_FORCE_DIAG
        GravDataResult[target].TreePotForceCorr = pot_fc_corr;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
        GravDataResult[target].tidal_tensorps = tidal_tensorps;
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
        GravDataResult[target].tidal_zeta = tidal_zeta;
#endif
#endif
#ifdef COMPUTE_JERK_IN_GRAVTREE
        GravDataResult[target].GravJerk = jerk;
#endif
#ifdef SINK_CALC_DISTANCES
        GravDataResult[target].Min_Distance_to_Sink = sqrt( Min_Distance_to_Sink2 );
        GravDataResult[target].Min_xyz_to_Sink = Min_xyz_to_Sink;   /* remember, dr = x_SINK - myx */
#ifdef SPECIAL_POINT_MOTION
        {
            GravDataResult[target].vel_of_nearest_special = vel_of_nearest_special;
            GravDataResult[target].acc_of_nearest_special = acc_of_nearest_special;
#ifdef SPECIAL_POINT_WEIGHTED_MOTION
            GravDataResult[target].weight_sum_for_special_point_smoothing = weight_sum_for_special_point_smoothing; /* weighted sum needed */
#endif
        }
#endif
#ifdef SINK_APPROACH_TIME_TRACKED
        GravDataResult[target].Min_Sink_Approach_Time = sqrt(Min_Sink_Approach_Time);
        GravDataResult[target].Min_Sink_Freefall_time = sqrt(sqrt(Min_Sink_Freefall_time)/All.G);
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
        GravDataResult[target].Min_Sink_FeedbackTime = sqrt(Min_Sink_FeedbackTime);
#endif
#endif
#endif // SINK_CALC_DISTANCES
        *exportflag = nodesinlist;
    }
    
    return ninteractions;
}





#ifdef BOX_PERIODIC
/*! This function computes the Ewald correction, and is needed if periodic
 *  boundary conditions together with a pure tree algorithm are used. Note
 *  that the ordinary tree walk does not carry out this correction directly
 *  as it was done in Gadget-1.1. Instead, the tree is walked a second
 *  time. This is actually faster because the "Ewald-Treewalk" can use a
 *  different opening criterion than the normal tree walk. In particular,
 *  the Ewald correction is negligible for particles that are very close,
 *  but it is large for particles that are far away (this is quite
 *  different for the normal direct force). So we can here use a different
 *  opening criterion. Sufficient accuracy is usually obtained if the node
 *  length has dropped to a certain fraction ~< 0.25 of the
 *  BoxLength. However, we may only short-cut the interaction list of the
 *  normal full Ewald tree walk if we are sure that the whole node and all
 *  daughter nodes "lie on the same side" of the periodic boundary,
 *  i.e. that the real tree walk would not find a daughter node or particle
 *  that was mapped to a different nearest neighbour position when the tree
 *  walk would be further refined.
 */
int force_treeevaluate_ewald_correction(int target, int mode, int *exportflag, int *exportnodecount, int *exportindex)
{
    struct NODE *nop = 0;
    int signx, signy, signz, nexp, i, j, k, openflag, task, no, cost, listindex = 0;
    double mass, r2, u, v, w, f1, f2, f3, f4, f5, f6, f7, f8;
    double boxsize, boxhalf, aold, xtmp; xtmp=0;
    Vec3<double> pos, dr;
    Vec3<MyDouble> acc = {};

    boxsize = All.BoxSize;
    boxhalf = 0.5 * All.BoxSize;

    cost = 0;
    if(mode == 0)
    {
        pos = P[target].Pos;
        aold = All.ErrTolForceAcc * P[target].OldAcc;
    }
    else
    {
        pos = GravDataGet[target].Pos;
        aold = All.ErrTolForceAcc * GravDataGet[target].OldAcc;
    }
    
    if(mode == 0)
    {
        no = All.MaxPart;        /* root node */
    }
    else
    {
        no = GravDataGet[target].NodeList[0];
        no = Nodes[no].u.d.nextnode;    /* open it */
    }
    
    while(no >= 0)
    {
        while(no >= 0)
        {
            if(no < All.MaxPart)    /* single particle */
            {
                /* the index of the node is the index of the particle */
                /* observe the sign */
                if(P[no].Ti_current != All.Ti_Current)
                {
#ifdef _OPENMP
#pragma omp critical(_particledriftewald_)
#endif
                    {
                        if(P[no].Ti_current != All.Ti_Current) {drift_particle(no, All.Ti_Current);}
                    }
                }

                dr = P[no].Pos - pos;
                mass = P[no].Mass;
            }
            else            /* we have an  internal node */
            {
                if(no >= All.MaxPart + MaxNodes)    /* pseudo particle */
                {
                    if(mode == 0)
                    {
                        if(exportflag[task = DomainTask[no - (All.MaxPart + MaxNodes)]] != target)
                        {
                            exportflag[task] = target;
                            exportnodecount[task] = NODELISTLENGTH;
                        }
                        
                        if(exportnodecount[task] == NODELISTLENGTH)
                        {
                            int exitFlag = 0;
#ifdef _OPENMP
#pragma omp critical(_nexportewald_)
#endif
                            {
                                if(Nexport >= All.BunchSize)
                                {
                                    /* out if buffer space. Need to discard work for this particle and interrupt */
                                    BufferFullFlag = 1;
                                    exitFlag = 1;
                                }
                                else
                                {
                                    nexp = Nexport;
                                    Nexport++;
                                }
                            }
                            if(exitFlag) {return -1;} /* buffer has filled -- important that only this and other buffer-full conditions return the negative condition for the routine */
                            
                            exportnodecount[task] = 0;
                            exportindex[task] = nexp;
                            DataIndexTable[nexp].Task = task;
                            DataIndexTable[nexp].Index = target;
                            DataIndexTable[nexp].IndexGet = nexp;
                        }
                        
                        DataNodeList[exportindex[task]].NodeList[exportnodecount[task]++] = DomainNodeIndex[no - (All.MaxPart + MaxNodes)];
                        
                        if(exportnodecount[task] < NODELISTLENGTH) {DataNodeList[exportindex[task]].NodeList[exportnodecount[task]] = -1;}
                    }
                    no = Nextnode[no - MaxNodes];
                    continue;
                }
                
                nop = &Nodes[no];
                
                if(mode == 1)
                {
                    if(nop->u.d.bitflags & (1 << BITFLAG_TOPLEVEL))    /* we reached a top-level node again, which means that we are done with the branch */
                    {
                        no = -1;
                        continue;
                    }
                }
                //if(nop->N_part <= 1) /* open cell */
                if(!(nop->u.d.bitflags & (1 << BITFLAG_MULTIPLEPARTICLES)))
                {
                    no = nop->u.d.nextnode;
                    continue;
                }
                if(nop->Ti_current != All.Ti_Current)
                {
#ifdef _OPENMP
#pragma omp critical(_nodedriftewald_)
#endif
                    {
                        if(nop->Ti_current != All.Ti_Current) {force_drift_node(no, All.Ti_Current);}
                    }
                }

                mass = nop->u.d.mass;
                dr = nop->u.d.s - pos;
            }
            GRAVITY_NEAREST_XYZ(dr[0],dr[1],dr[2],-1);

            if(no < All.MaxPart)
            {no = Nextnode[no];}
            else            /* we have an internal node. Need to check opening criterion */
            {
                openflag = 0;
                r2 = dr.norm_sq();
                if(r2 <= 0) {r2=MIN_REAL_NUMBER;}
                if(All.ErrTolTheta)    /* check Barnes-Hut opening criterion */
                {
                    if(nop->len * nop->len > r2 * All.ErrTolTheta * All.ErrTolTheta)
                    {
                        openflag = 1;
                    }
                }
#ifndef GRAVITY_HYBRID_OPENING_CRIT
                else        /* check relative opening criterion */
#else
                    if(!(All.Ti_Current == 0 && RestartFlag != 1))
#endif
                    {
                        if(mass * nop->len * nop->len > r2 * r2 * aold)
                        {
                            openflag = 1;
                        }
                        else
                        {
                            if(GRAVITY_NGB_PERIODIC_BOX_LONG_X(nop->center[0] - pos[0], nop->center[1] - pos[1], nop->center[2] - pos[2], -1) < 0.60 * nop->len)
                            {
                                if(GRAVITY_NGB_PERIODIC_BOX_LONG_Y(nop->center[0] - pos[0], nop->center[1] - pos[1], nop->center[2] - pos[2], -1) < 0.60 * nop->len)
                                {
                                    if(GRAVITY_NGB_PERIODIC_BOX_LONG_Z(nop->center[0] - pos[0], nop->center[1] - pos[1], nop->center[2] - pos[2], -1) < 0.60 * nop->len)
                                    {
                                        openflag = 1;
                                    }
                                }
                            }
                        }
                    }

                if(openflag)
                {
                    /* now we check if we can avoid opening the cell */
#ifdef GRAVITY_PERIODIC_XY
                    /* open nodes that straddle the x/y half-box shell (their members map to different images) or are too large for the
                       tabulated correction to be linear across them; z is open. the shear y-shift is fixed by the x-image, so check x first */
                    Vec3<double> dc = nop->center - pos; GRAVITY_NEAREST_XYZ(dc[0],dc[1],dc[2],-1);
                    if(fabs(dc[0]) > 0.5 * (boxSize_X - nop->len) || fabs(dc[1]) > 0.5 * (boxSize_Y - nop->len) || nop->len > 0.20 * DMIN(boxSize_X, boxSize_Y))
                    {
                        no = nop->u.d.nextnode;
                        continue;
                    }
#else
                    u = nop->center[0] - pos[0];
                    if(u > boxhalf) {u -= boxsize;}
                    if(u < -boxhalf) {u += boxsize;}
                    if(fabs(u) > 0.5 * (boxsize - nop->len))
                    {
                        no = nop->u.d.nextnode;
                        continue;
                    }

                    u = nop->center[1] - pos[1];
                    if(u > boxhalf) {u -= boxsize;}
                    if(u < -boxhalf) {u += boxsize;}
                    if(fabs(u) > 0.5 * (boxsize - nop->len))
                    {
                        no = nop->u.d.nextnode;
                        continue;
                    }

                    u = nop->center[2] - pos[2];
                    if(u > boxhalf) {u -= boxsize;}
                    if(u < -boxhalf) {u += boxsize;}
                    if(fabs(u) > 0.5 * (boxsize - nop->len))
                    {
                        no = nop->u.d.nextnode;
                        continue;
                    }
                    
                    /* if the cell is too large, we need to refine it further */
                    if(nop->len > 0.20 * boxsize)
                    {
                        /* cell is too large */
                        no = nop->u.d.nextnode;
                        continue;
                    }
#endif
                }
                
                no = nop->u.d.sibling;    /* ok, node can be used */
            }
            
            /* compute the Ewald correction force */
#ifdef GRAVITY_PERIODIC_XY
            {double drc[3] = {dr[0], dr[1], dr[2]}, ac[3]; ewald_xy_corr(drc, ac, NULL); for(int d=0; d<3; d++) {acc[d] += mass * ac[d];}}
            cost++; continue;
#endif
            if(dr[0] < 0)
            {
                dr[0] = -dr[0];
                signx = +1;
            }
            else
            {signx = -1;}
            if(dr[1] < 0)
            {
                dr[1] = -dr[1];
                signy = +1;
            }
            else
            {signy = -1;}
            if(dr[2] < 0)
            {
                dr[2] = -dr[2];
                signz = +1;
            }
            else
            {signz = -1;}
            u = dr[0] * fac_intp;
            i = (int) u;
            if(i >= EN) {i = EN - 1;}
            u -= i;
            v = dr[1] * fac_intp;
            j = (int) v;
            if(j >= EN) {j = EN - 1;}
            v -= j;
            w = dr[2] * fac_intp;
            k = (int) w;
            if(k >= EN) {k = EN - 1;}
            w -= k;
            /* compute factors for trilinear interpolation */
            f1 = (1 - u) * (1 - v) * (1 - w);
            f2 = (1 - u) * (1 - v) * (w);
            f3 = (1 - u) * (v) * (1 - w);
            f4 = (1 - u) * (v) * (w);
            f5 = (u) * (1 - v) * (1 - w);
            f6 = (u) * (1 - v) * (w);
            f7 = (u) * (v) * (1 - w);
            f8 = (u) * (v) * (w);
            acc[0] += (mass * signx * (fcorrx[i][j][k] * f1 +
                                      fcorrx[i][j][k + 1] * f2 +
                                      fcorrx[i][j + 1][k] * f3 +
                                      fcorrx[i][j + 1][k + 1] * f4 +
                                      fcorrx[i + 1][j][k] * f5 +
                                      fcorrx[i + 1][j][k + 1] * f6 +
                                      fcorrx[i + 1][j + 1][k] * f7 + fcorrx[i + 1][j + 1][k + 1] * f8));
            acc[1] +=
            (mass * signy *
             (fcorry[i][j][k] * f1 + fcorry[i][j][k + 1] * f2 +
              fcorry[i][j + 1][k] * f3 + fcorry[i][j + 1][k + 1] * f4 + fcorry[i + 1]
              [j][k] * f5 + fcorry[i + 1][j][k + 1] * f6 + fcorry[i + 1][j + 1][k] *
              f7 + fcorry[i + 1][j + 1][k + 1] * f8));
            acc[2] +=
            (mass * signz *
             (fcorrz[i][j][k] * f1 + fcorrz[i][j][k + 1] * f2 +
              fcorrz[i][j + 1][k] * f3 + fcorrz[i][j + 1][k + 1] * f4 + fcorrz[i + 1]
              [j][k] * f5 + fcorrz[i + 1][j][k + 1] * f6 + fcorrz[i + 1][j + 1][k] *
              f7 + fcorrz[i + 1][j + 1][k + 1] * f8));
            cost++;
        }
        
        if(mode == 1)
        {
            listindex++;
            if(listindex < NODELISTLENGTH)
            {
                no = GravDataGet[target].NodeList[listindex];
                if(no >= 0) {no = Nodes[no].u.d.nextnode;}    /* open it */
            }
        }
    }
    
    /* add the result at the proper place */
    
    if(mode == 0)
    {
        P[target].GravAccel += acc;
    }
    else
    {
        GravDataResult[target].Acc = acc;
    }

    return cost;
}
#endif // #ifdef BOX_PERIODIC //




/*! This routine computes the gravitational potential by walking the
 *  tree. The same opening criteria is used as for the gravitational force
 *  walk.
 */
/*! This function also computes the short-range potential when the TreePM
 *  algorithm is used. This potential is the Newtonian potential, modified
 *  by a complementary error function.
 */
int force_treeevaluate_potential(int target, int mode, int *nexport, int *nsend_local)
{
    struct NODE *nop = 0;
    MyDouble pot;
    int no, ptype, task, nexport_save, listindex = 0;
    double r2, dx, dy, dz, mass, r, u, h, h_inv, pos_x, pos_y, pos_z, aold, fac_pot, dxx, dyy, dzz, soft = 0;
#ifdef PMGRID
    int tabindex;
    double eff_dist, rcut, asmth, asmthfac;
#endif
    
    nexport_save = *nexport;
    pot = 0;
#ifdef PMGRID
    rcut = All.Rcut[0];
    asmth = All.Asmth[0];
#endif
    if(mode == 0)
    {
        pos_x = P[target].Pos[0];
        pos_y = P[target].Pos[1];
        pos_z = P[target].Pos[2];
        ptype = P[target].Type;
        aold = All.ErrTolForceAcc * P[target].OldAcc;
        soft = ForceSoftening_KernelRadius(target);
#if defined(PMGRID) && defined(PM_PLACEHIGHRESREGION)
        if(pmforce_is_particle_high_res(ptype, P[target].Pos))
        {
            rcut = All.Rcut[1];
            asmth = All.Asmth[1];
        }
#endif
    }
    else
    {
        pos_x = GravDataGet[target].Pos[0];
        pos_y = GravDataGet[target].Pos[1];
        pos_z = GravDataGet[target].Pos[2];
        ptype = GravDataGet[target].Type;
        aold = All.ErrTolForceAcc * GravDataGet[target].OldAcc;
        soft = GravDataGet[target].Soft;
#if defined(PMGRID) && defined(PM_PLACEHIGHRESREGION)
        if(pmforce_is_particle_high_res(ptype, GravDataGet[target].Pos))
        {
            rcut = All.Rcut[1];
            asmth = All.Asmth[1];
        }
#endif
    }
    
#ifdef PMGRID
    asmthfac = 0.5 / asmth * (NTAB / 3.0);
#endif
    if(mode == 0)
    {
        no = All.MaxPart;        /* root node */
    }
    else
    {
        no = GravDataGet[target].NodeList[0];
        no = Nodes[no].u.d.nextnode;    /* open it */
    }
    
    while(no >= 0)
    {
        while(no >= 0)
        {
            if(no < All.MaxPart)    /* single particle */
            {
                /* the index of the node is the index of the particle */
                /* observe the sign  */
                if(P[no].Ti_current != All.Ti_Current) {drift_particle(no, All.Ti_Current);}
                dx = P[no].Pos[0] - pos_x;
                dy = P[no].Pos[1] - pos_y;
                dz = P[no].Pos[2] - pos_z;
                mass = P[no].Mass;
            }
            else
            {
                if(no >= All.MaxPart + MaxNodes)    /* pseudo particle */
                {
                    if(mode == 0)
                    {
                        if(Exportflag[task = DomainTask[no - (All.MaxPart + MaxNodes)]] != target)
                        {
                            Exportflag[task] = target;
                            Exportnodecount[task] = NODELISTLENGTH;
                        }
                        
                        if(Exportnodecount[task] == NODELISTLENGTH)
                        {
                            if(*nexport >= All.BunchSize)
                            {
                                *nexport = nexport_save;
                                if(nexport_save == 0) {endrun(13002);} /* in this case, the buffer is too small to process even a single particle */
                                for(task = 0; task < NTask; task++) {nsend_local[task] = 0;}
                                for(no = 0; no < nexport_save; no++) {nsend_local[DataIndexTable[no].Task]++;}
                                return -1; /* buffer has filled -- important that only this and other buffer-full conditions return the negative condition for the routine */
                            }
                            Exportnodecount[task] = 0;
                            Exportindex[task] = *nexport;
                            DataIndexTable[*nexport].Task = task;
                            DataIndexTable[*nexport].Index = target;
                            DataIndexTable[*nexport].IndexGet = *nexport;
                            *nexport = *nexport + 1;
                            nsend_local[task]++;
                        }
                        
                        DataNodeList[Exportindex[task]].NodeList[Exportnodecount[task]++] = DomainNodeIndex[no - (All.MaxPart + MaxNodes)];
                        if(Exportnodecount[task] < NODELISTLENGTH) {DataNodeList[Exportindex[task]].NodeList[Exportnodecount[task]] = -1;}
                    }
                    no = Nextnode[no - MaxNodes];
                    continue;
                }
                
                nop = &Nodes[no];
                if(mode == 1)
                {
                    if(nop->u.d.bitflags & (1 << BITFLAG_TOPLEVEL))    /* we reached a top-level node again, which means that we are done with the branch */
                    {
                        no = -1;
                        continue;
                    }
                }
                //if(nop->N_part <= 1) /* open cell */
                if(!(nop->u.d.bitflags & (1 << BITFLAG_MULTIPLEPARTICLES)))
                {
                    no = nop->u.d.nextnode;
                    continue;
                }
                if(nop->Ti_current != All.Ti_Current) {force_drift_node(no, All.Ti_Current);}
                mass = nop->u.d.mass;
                dx = nop->u.d.s[0] - pos_x;
                dy = nop->u.d.s[1] - pos_y;
                dz = nop->u.d.s[2] - pos_z;
            }
            GRAVITY_NEAREST_XYZ(dx,dy,dz,-1);
            r2 = dx * dx + dy * dy + dz * dz;
            if(no < All.MaxPart)
            {
                h = soft; /* set softening */
                no = Nextnode[no];
            }
            else            /* we have an internal node. Need to check opening criterion */
            {
#ifdef PMGRID
                /* check whether we can stop walking along this branch */
                if(no >= All.MaxPart + MaxNodes)    /* pseudo particle */
                {
                    if(mode == 0)
                    {
                        if(Exportflag[task = DomainTask[no - (All.MaxPart + MaxNodes)]] != target)
                        {
                            Exportflag[task] = target;
                            DataIndexTable[*nexport].Index = target;
                            DataIndexTable[*nexport].Task = task;    /* Destination task */
                            *nexport = *nexport + 1;
                            nsend_local[task]++;
                        }
                    }
                    no = Nextnode[no - MaxNodes];
                    continue;
                }
                
                eff_dist = rcut + 0.5 * nop->len;
                dxx = nop->center[0] - pos_x;    /* observe the sign ! */
                dyy = nop->center[1] - pos_y;    /* this vector is -y in my thesis notation */
                dzz = nop->center[2] - pos_z;
                GRAVITY_NEAREST_XYZ(dxx,dyy,dzz,-1);
                if(dxx < -eff_dist || dxx > eff_dist)
                {
                    no = nop->u.d.sibling;
                    continue;
                }
                
                if(dyy < -eff_dist || dyy > eff_dist)
                {
                    no = nop->u.d.sibling;
                    continue;
                }
                
                if(dzz < -eff_dist || dzz > eff_dist)
                {
                    no = nop->u.d.sibling;
                    continue;
                }
#else // PMGRID
                dxx = nop->center[0] - pos_x;    /* observe the sign ! */
                dyy = nop->center[1] - pos_y;    /* this vector is -y in my thesis notation */
                dzz = nop->center[2] - pos_z;
                GRAVITY_NEAREST_XYZ(dxx,dyy,dzz,-1);
#endif // PMGRID
                
                if(All.ErrTolTheta)    /* check Barnes-Hut opening criterion */
                {
                    if(nop->len * nop->len > r2 * All.ErrTolTheta * All.ErrTolTheta)
                    {
                        /* open cell */
                        no = nop->u.d.nextnode;
                        continue;
                    }
                }
#ifndef GRAVITY_HYBRID_OPENING_CRIT
                else        /* check relative opening criterion */
#else
                    if(!(All.Ti_Current == 0 && RestartFlag != 1))
#endif
                    {
                        
                        /* force node to open if we are within the gravitational softening length */
                        if((r2 < (soft+0.6*nop->len)*(soft+0.6*nop->len)) || (r2 < (nop->maxsoft+0.6*nop->len)*(nop->maxsoft+0.6*nop->len)))
                        {
                            no = nop->u.d.nextnode;
                            continue;
                        }
                        
                        if(mass * nop->len * nop->len > r2 * r2 * aold)
                        {
                            /* open cell */
                            no = nop->u.d.nextnode;
                            continue;
                        }
                        
                        if(fabs(dxx) < 0.60 * nop->len)
                        {
                            if(fabs(dyy) < 0.60 * nop->len)
                            {
                                if(fabs(dzz) < 0.60 * nop->len)
                                {
                                    no = nop->u.d.nextnode;
                                    continue;
                                }
                            }
                        }
                    }
                
                h = soft; // set h if not already set above
                if(h < nop->maxsoft) {if(r2 < nop->maxsoft * nop->maxsoft) {no = nop->u.d.nextnode; continue;}}
                no = nop->u.d.sibling;    /* node can be used */
            }
            
            r = sqrt(r2);
#ifdef PMGRID
            tabindex = (int) (r * asmthfac);
            if(tabindex < NTAB && tabindex >= 0)
#endif
            {
#ifdef PMGRID
                fac_pot = shortrange_table_potential[tabindex];
#else
                fac_pot = 1;
#endif
                if(r >= h) {pot += (-fac_pot * mass / r);} else {
                    h_inv = 1.0 / h; u = r * h_inv;
                    pot += ( fac_pot * mass * kernel_gravity(u, h_inv, 1, -1) );
                }
            }
#if defined(GRAVITY_PERIODIC_XY)
            {double drc[3] = {dx, dy, dz}, ac[3], pc; ewald_xy_corr(drc, ac, &pc); pot += mass * pc;}
#elif defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC) && !defined(PMGRID)
            pot += (mass * ewald_pot_corr(dx, dy, dz));
#endif
        }
        if(mode == 1)
        {
            listindex++;
            if(listindex < NODELISTLENGTH)
            {
                no = GravDataGet[target].NodeList[listindex];
                if(no >= 0) {no = Nodes[no].u.d.nextnode;}    /* open it */
            }
        }
    }
    
    /* store result at the proper place */
#if defined(EVALPOTENTIAL) || defined(COMPUTE_POTENTIAL_ENERGY) || defined(OUTPUT_POTENTIAL)
    if(mode == 0) {P[target].Potential = pot;} else {PotDataResult[target].Potential = pot;}
#endif
    return 0;
}





#ifdef SUBFIND
int subfind_force_treeevaluate_potential(int target, int mode, int *nexport, int *nsend_local)
{
    struct NODE *nop = 0;
    MyDouble pot;
    int no, ptype, task, nexport_save, listindex = 0;
    double r2, dx, dy, dz, mass, r, u, h, h_inv, pos_x, pos_y, pos_z, soft=0;
    
    nexport_save = *nexport;
    pot = 0;
    if(mode == 0)
    {
        pos_x = P[target].Pos[0];
        pos_y = P[target].Pos[1];
        pos_z = P[target].Pos[2];
        ptype = P[target].Type;
        soft  = ForceSoftening_KernelRadius(target);
    }
    else
    {
        pos_x = GravDataGet[target].Pos[0];
        pos_y = GravDataGet[target].Pos[1];
        pos_z = GravDataGet[target].Pos[2];
        ptype = GravDataGet[target].Type;
        soft  = GravDataGet[target].Soft;
    }
    
    h = soft; h_inv = 1.0 / h;
    
    if(mode == 0)
    {
        no = All.MaxPart;        /* root node */
    }
    else
    {
        no = GravDataGet[target].NodeList[0];
        no = Nodes[no].u.d.nextnode;    /* open it */
    }
    
    while(no >= 0)
    {
        while(no >= 0)
        {
            if(no < All.MaxPart)    /* single particle */
            {
                /* the index of the node is the index of the particle */
                /* observe the sign */
                
                dx = P[no].Pos[0] - pos_x;
                dy = P[no].Pos[1] - pos_y;
                dz = P[no].Pos[2] - pos_z;
                mass = P[no].Mass;
            }
            else
            {
                if(no >= All.MaxPart + MaxNodes)    /* pseudo particle */
                {
                    if(mode == 0)
                    {
                        if(Exportflag[task = DomainTask[no - (All.MaxPart + MaxNodes)]] != target)
                        {
                            Exportflag[task] = target;
                            Exportnodecount[task] = NODELISTLENGTH;
                        }
                        
                        if(Exportnodecount[task] == NODELISTLENGTH)
                        {
                            if(*nexport >= All.BunchSize)
                            {
                                *nexport = nexport_save;
                                if(nexport_save == 0) {endrun(13001);} /* in this case, the buffer is too small to process even a single particle */
                                for(task = 0; task < NTask; task++) {nsend_local[task] = 0;}
                                for(no = 0; no < nexport_save; no++) {nsend_local[DataIndexTable[no].Task]++;}
                                return -1; /* buffer has filled -- important that only this and other buffer-full conditions return the negative condition for the routine */
                            }
                            Exportnodecount[task] = 0;
                            Exportindex[task] = *nexport;
                            DataIndexTable[*nexport].Task = task;
                            DataIndexTable[*nexport].Index = target;
                            DataIndexTable[*nexport].IndexGet = *nexport;
                            *nexport = *nexport + 1;
                            nsend_local[task]++;
                        }
                        
                        DataNodeList[Exportindex[task]].NodeList[Exportnodecount[task]++] = DomainNodeIndex[no - (All.MaxPart + MaxNodes)];
                        if(Exportnodecount[task] < NODELISTLENGTH) {DataNodeList[Exportindex[task]].NodeList[Exportnodecount[task]] = -1;}
                    }
                    no = Nextnode[no - MaxNodes];
                    continue;
                }
                
                nop = &Nodes[no];
                if(mode == 1)
                {
                    if(nop->u.d.bitflags & (1 << BITFLAG_TOPLEVEL))    /* we reached a top-level node again, which means that we are done with the branch */
                    {
                        no = -1;
                        continue;
                    }
                }
                
                mass = nop->u.d.mass;
                //if(nop->N_part <= 1)
                if(!(nop->u.d.bitflags & (1 << BITFLAG_MULTIPLEPARTICLES)))
                {
                    if(mass) /* open cell */
                    {
                        no = nop->u.d.nextnode;
                        continue;
                    }
                }
                
                dx = nop->u.d.s[0] - pos_x;
                dy = nop->u.d.s[1] - pos_y;
                dz = nop->u.d.s[2] - pos_z;
            }
            GRAVITY_NEAREST_XYZ(dx,dy,dz,-1);
            r2 = dx * dx + dy * dy + dz * dz;
            if(no < All.MaxPart)
            {
                no = Nextnode[no];
            }
            else            /* we have an internal node. Need to check opening criterion */
            {
                /* check Barnes-Hut opening criterion */
                double ErrTolThetaSubfind = All.ErrTolTheta;
                if(nop->len * nop->len > r2 * ErrTolThetaSubfind * ErrTolThetaSubfind)
                {
                    /* open cell */
                    if(mass)
                    {
                        no = nop->u.d.nextnode;
                        continue;
                    }
                }
                no = nop->u.d.sibling;    /* node can be used */
            }
            
            r = sqrt(r2);
            if(r >= h)
            {pot += (-mass / r);}
            else
            {
                u = r * h_inv;
                pot += ( mass * kernel_gravity(u, h_inv, 1, -1) );
            }
        }
        if(mode == 1)
        {
            listindex++;
            if(listindex < NODELISTLENGTH)
            {
                no = GravDataGet[target].NodeList[listindex];
                if(no >= 0) {no = Nodes[no].u.d.nextnode;}    /* open it */
            }
        }
    }
    
    /* store result at the proper place */
    
    if(mode == 0)
        P[target].u.DM_Potential = pot;
    else
        PotDataResult[target].Potential = pot;
    return 0;
}
#endif // SUBFIND //




/*! This function allocates the memory used for storage of the tree and of
 *  auxiliary arrays needed for tree-walk and link-lists.  Usually,
 *  maxnodes approximately equal to 0.7*maxpart is sufficient to store the
 *  tree for up to maxpart particles.
 */
void force_treeallocate(int maxnodes, int maxpart)
{
    int i;
    size_t bytes;
    double allbytes = 0, allbytes_topleaves = 0;
    double u;
    
    tree_allocated_flag = 1;
    DomainNodeIndex = (int *) mymalloc("DomainNodeIndex", bytes = NTopleaves * sizeof(int));
    allbytes_topleaves += bytes;
    MaxNodes = maxnodes;
    if(!(Nodes_base = (struct NODE *) mymalloc("Nodes_base", bytes = (MaxNodes + 1) * sizeof(struct NODE))))
    {
        printf("failed to allocate memory for %d tree-nodes (%g MB).\n", MaxNodes, bytes / (1024.0 * 1024.0));
        endrun(3);
    }
    allbytes += bytes;
    if(!
       (Extnodes_base =
        (struct extNODE *) mymalloc("Extnodes_base", bytes = (MaxNodes + 1) * sizeof(struct extNODE))))
    {
        printf("failed to allocate memory for %d tree-extnodes (%g MB).\n", MaxNodes, bytes / (1024.0 * 1024.0));
        endrun(3);
    }
    allbytes += bytes;
    Nodes = Nodes_base - All.MaxPart;
    Extnodes = Extnodes_base - All.MaxPart;
    if(!(Nextnode = (int *) mymalloc("Nextnode", bytes = (maxpart + NTopnodes) * sizeof(int))))
    {
        printf("Failed to allocate %d spaces for 'Nextnode' array (%g MB)\n",
               maxpart + NTopnodes, bytes / (1024.0 * 1024.0));
        endrun(8267342);
    }
    allbytes += bytes;
    if(!(Father = (int *) mymalloc("Father", bytes = (maxpart) * sizeof(int))))
    {
        printf("Failed to allocate %d spaces for 'Father' array (%g MB)\n", maxpart, bytes / (1024.0 * 1024.0));
        endrun(438965237);
    }
    allbytes += bytes;
    if(first_flag == 0)
    {
        first_flag = 1;
        if(ThisTask == 0)
            printf
            ("Allocated %g MByte for tree, and %g Mbyte for top-leaves.  (presently allocated %g MB)\n",
             allbytes / (1024.0 * 1024.0), allbytes_topleaves / (1024.0 * 1024.0),
             AllocatedBytes / (1024.0 * 1024.0));
        for(i = 0; i < NTAB; i++)
        {
            u = 3.0 / NTAB * (i + 0.5);
            shortrange_table[i] = erfc(u) + 2.0 * u / sqrt(M_PI) * exp(-u * u);
            shortrange_table_potential[i] = erfc(u);
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
            shortrange_table_tidal[i] = 4.0 * u * u * u / sqrt(M_PI) * exp(-u * u);
#endif
        }
    }
}


/*! This function frees the memory allocated for the tree, i.e. it frees
 *  the space allocated by the function force_treeallocate().
 */
void force_treefree(void)
{
    if(tree_allocated_flag)
    {
        force_motion_bounds_reset(0);
        myfree(Father);
        myfree(Nextnode);
        myfree(Extnodes_base);
        myfree(Nodes_base);
        myfree(DomainNodeIndex);
        tree_allocated_flag = 0;
    }
}





/*! This function dumps some of the basic particle data to a file. In case
 *  the tree construction fails, it is called just before the run
 *  terminates with an error message. Examination of the generated file may
 *  then give clues to what caused the problem.
 */
void dump_particles(void)
{
    FILE *fd;
    char buffer[DEFAULT_PATH_BUFFERSIZE_TOUSE];
    int i;
    
    snprintf(buffer, DEFAULT_PATH_BUFFERSIZE_TOUSE, "particles%d.dat", ThisTask);
    fd = fopen(buffer, "w");
    my_fwrite(&NumPart, 1, sizeof(int), fd);
    for(i = 0; i < NumPart; i++)
        my_fwrite(&P[i].Pos[0], 3, sizeof(MyFloat), fd);
    for(i = 0; i < NumPart; i++)
        my_fwrite(&P[i].Vel[0], 3, sizeof(MyFloat), fd);
    for(i = 0; i < NumPart; i++)
        my_fwrite(&P[i].ID, 1, sizeof(int), fd);
    fclose(fd);
}



#ifdef BOX_PERIODIC

/*! This function initializes tables with the correction force and the
 *  correction potential due to the periodic images of a point mass located
 *  at the origin. These corrections are obtained by Ewald summation. (See
 *  Hernquist, Bouchet, Suto, ApJS, 1991, 75, 231) The correction fields
 *  are used to obtain the full periodic force if periodic boundaries
 *  combined with the pure tree algorithm are used. For the TreePM
 *  algorithm, the Ewald correction is not used.
 *
 *  The correction fields are stored on disk once they are computed. If a
 *  corresponding file is found, they are loaded from disk to speed up the
 *  initialization.  The Ewald summation is done in parallel, i.e. the
 *  processors share the work to compute the tables if needed.
 */
void ewald_init(void)
{
#if !defined(SELFGRAVITY_OFF) && !defined(GRAVITY_PERIODIC_XY) /* GRAVITY_PERIODIC_XY fills its own tables (ewald_xy_update) */
    int i, j, k, beg, len, size, n, task, count;
    double x[3], force[3];
    char buf[DEFAULT_PATH_BUFFERSIZE_TOUSE];
    FILE *fd;
    
    if(ThisTask == 0) {printf("Initializing Ewald correction...\n");}
    
    snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "ewald_spc_table_%d_dbl.dat", EN);
    if((fd = fopen(buf, "r")))
    {
        my_fread(&fcorrx[0][0][0], sizeof(MyFloat), (EN + 1) * (EN + 1) * (EN + 1), fd);
        my_fread(&fcorry[0][0][0], sizeof(MyFloat), (EN + 1) * (EN + 1) * (EN + 1), fd);
        my_fread(&fcorrz[0][0][0], sizeof(MyFloat), (EN + 1) * (EN + 1) * (EN + 1), fd);
        my_fread(&potcorr[0][0][0], sizeof(MyFloat), (EN + 1) * (EN + 1) * (EN + 1), fd);
        fclose(fd);
    }
    else
    {
        if(ThisTask == 0) {printf("\nNo Ewald tables in file `%s' found.\nRecomputing them...\n", buf);}
        
        /* ok, let's recompute things. Actually, we do that in parallel. */
        
        size = (EN + 1) * (EN + 1) * (EN + 1) / NTask;
        beg = ThisTask * size;
        len = size;
        if(ThisTask == (NTask - 1))
            len = (EN + 1) * (EN + 1) * (EN + 1) - beg;
        for(i = 0, count = 0; i <= EN; i++)
            for(j = 0; j <= EN; j++)
                for(k = 0; k <= EN; k++)
                {
                    n = (i * (EN + 1) + j) * (EN + 1) + k;
                    if(n >= beg && n < (beg + len))
                    {
                        if((count % (len / 20)) == 0) {PRINT_STATUS("%4.1f percent done", count / (len / 100.0));}
                        x[0] = 0.5 * ((double) i) / EN;
                        x[1] = 0.5 * ((double) j) / EN;
                        x[2] = 0.5 * ((double) k) / EN;
                        ewald_force(i, j, k, x, force);
                        fcorrx[i][j][k] = force[0];
                        fcorry[i][j][k] = force[1];
                        fcorrz[i][j][k] = force[2];
                        if(i + j + k == 0)
                            potcorr[i][j][k] = 2.8372975;
                        else
                            potcorr[i][j][k] = ewald_psi(x);
                        count++;
                    }
                }
        
        for(task = 0; task < NTask; task++)
        {
            beg = task * size;
            len = size;
            if(task == (NTask - 1))
                len = (EN + 1) * (EN + 1) * (EN + 1) - beg;
            MPI_Bcast(&fcorrx[0][0][beg], len * sizeof(MyFloat), MPI_BYTE, task, MPI_COMM_WORLD);
            MPI_Bcast(&fcorry[0][0][beg], len * sizeof(MyFloat), MPI_BYTE, task, MPI_COMM_WORLD);
            MPI_Bcast(&fcorrz[0][0][beg], len * sizeof(MyFloat), MPI_BYTE, task, MPI_COMM_WORLD);
            MPI_Bcast(&potcorr[0][0][beg], len * sizeof(MyFloat), MPI_BYTE, task, MPI_COMM_WORLD);
        }
        
        if(ThisTask == 0)
        {
            printf("\nwriting Ewald tables to file `%s'\n", buf);
            if((fd = fopen(buf, "w")))
            {
                my_fwrite(&fcorrx[0][0][0], sizeof(MyFloat), (EN + 1) * (EN + 1) * (EN + 1), fd);
                my_fwrite(&fcorry[0][0][0], sizeof(MyFloat), (EN + 1) * (EN + 1) * (EN + 1), fd);
                my_fwrite(&fcorrz[0][0][0], sizeof(MyFloat), (EN + 1) * (EN + 1) * (EN + 1), fd);
                my_fwrite(&potcorr[0][0][0], sizeof(MyFloat), (EN + 1) * (EN + 1) * (EN + 1), fd);
                fclose(fd);
            }
        }
    }
    
    fac_intp = 2 * EN / All.BoxSize;
    for(i = 0; i <= EN; i++)
        for(j = 0; j <= EN; j++)
            for(k = 0; k <= EN; k++)
            {
                potcorr[i][j][k] /= All.BoxSize;
                fcorrx[i][j][k] /= All.BoxSize * All.BoxSize;
                fcorry[i][j][k] /= All.BoxSize * All.BoxSize;
                fcorrz[i][j][k] /= All.BoxSize * All.BoxSize;
            }
    
    if(ThisTask == 0) {printf(" ..initialization of periodic boundaries finished.\n");}
#endif // #ifndef SELFGRAVITY_OFF
}


/*! This function looks up the correction potential due to the infinite
 *  number of periodic particle/node images. We here use tri-linear
 *  interpolation to get it from the precomputed table, which contains
 *  one octant around the target particle at the origin. The other
 *  octants are obtained from it by exploiting symmetry properties.
 */
double ewald_pot_corr(double dx, double dy, double dz)
{
    int i, j, k;
    double u, v, w;
    double f1, f2, f3, f4, f5, f6, f7, f8;
    
    if(dx < 0)
        dx = -dx;
    if(dy < 0)
        dy = -dy;
    if(dz < 0)
        dz = -dz;
    u = dx * fac_intp;
    i = (int) u;
    if(i >= EN)
        i = EN - 1;
    u -= i;
    v = dy * fac_intp;
    j = (int) v;
    if(j >= EN)
        j = EN - 1;
    v -= j;
    w = dz * fac_intp;
    k = (int) w;
    if(k >= EN)
        k = EN - 1;
    w -= k;
    f1 = (1 - u) * (1 - v) * (1 - w);
    f2 = (1 - u) * (1 - v) * (w);
    f3 = (1 - u) * (v) * (1 - w);
    f4 = (1 - u) * (v) * (w);
    f5 = (u) * (1 - v) * (1 - w);
    f6 = (u) * (1 - v) * (w);
    f7 = (u) * (v) * (1 - w);
    f8 = (u) * (v) * (w);
    return potcorr[i][j][k] * f1 +
    potcorr[i][j][k + 1] * f2 +
    potcorr[i][j + 1][k] * f3 +
    potcorr[i][j + 1][k + 1] * f4 +
    potcorr[i + 1][j][k] * f5 +
    potcorr[i + 1][j][k + 1] * f6 + potcorr[i + 1][j + 1][k] * f7 + potcorr[i + 1][j + 1][k + 1] * f8;
}



/*! This function computes the potential correction term by means of Ewald
 *  summation.
 */
double ewald_psi(double x[3])
{
    double alpha, psi;
    double r, sum1, sum2, hdotx;
    double dx[3];
    int i, n[3], h[3], h2;
    
    alpha = 2.0;
    for(n[0] = -4, sum1 = 0; n[0] <= 4; n[0]++)
        for(n[1] = -4; n[1] <= 4; n[1]++)
            for(n[2] = -4; n[2] <= 4; n[2]++)
            {
                for(i = 0; i < 3; i++)
                    dx[i] = x[i] - n[i];
                r = sqrt(dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]);
                sum1 += erfc(alpha * r) / r;
            }
    
    for(h[0] = -4, sum2 = 0; h[0] <= 4; h[0]++)
        for(h[1] = -4; h[1] <= 4; h[1]++)
            for(h[2] = -4; h[2] <= 4; h[2]++)
            {
                hdotx = x[0] * h[0] + x[1] * h[1] + x[2] * h[2];
                h2 = h[0] * h[0] + h[1] * h[1] + h[2] * h[2];
                if(h2 > 0)
                    sum2 += 1 / (M_PI * h2) * exp(-M_PI * M_PI * h2 / (alpha * alpha)) * cos(2 * M_PI * hdotx);
            }
    
    r = sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
    psi = M_PI / (alpha * alpha) - sum1 - sum2 + 1 / r;
    return psi;
}


/*! This function computes the force correction term (difference between full
 *  force of infinite lattice and nearest image) by Ewald summation.
 */
void ewald_force(int iii, int jjj, int kkk, double x[3], double force[3])
{
    double alpha, r2;
    double r, val, hdotx, dx[3];
    int i, h[3], n[3], h2;
    
    alpha = 2.0;
    for(i = 0; i < 3; i++)
        force[i] = 0;
    if(iii == 0 && jjj == 0 && kkk == 0)
        return;
    r2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
    for(i = 0; i < 3; i++)
        force[i] += x[i] / (r2 * sqrt(r2));
    for(n[0] = -4; n[0] <= 4; n[0]++)
        for(n[1] = -4; n[1] <= 4; n[1]++)
            for(n[2] = -4; n[2] <= 4; n[2]++)
            {
                for(i = 0; i < 3; i++)
                    dx[i] = x[i] - n[i];
                r = sqrt(dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]);
                val = erfc(alpha * r) + 2 * alpha * r / sqrt(M_PI) * exp(-alpha * alpha * r * r);
                for(i = 0; i < 3; i++)
                    force[i] -= dx[i] / (r * r * r) * val;
            }
    
    for(h[0] = -4; h[0] <= 4; h[0]++)
        for(h[1] = -4; h[1] <= 4; h[1]++)
            for(h[2] = -4; h[2] <= 4; h[2]++)
            {
                hdotx = x[0] * h[0] + x[1] * h[1] + x[2] * h[2];
                h2 = h[0] * h[0] + h[1] * h[1] + h[2] * h[2];
                if(h2 > 0)
                {
                    val = 2.0 / ((double) h2) * exp(-M_PI * M_PI * h2 / (alpha * alpha)) * sin(2 * M_PI * hdotx);
                    for(i = 0; i < 3; i++)
                        force[i] -= h[i] * val;
                }
            }
}
#endif // #ifdef BOX_PERIODIC //


/*! Particle i's position and kernel radius at All.Ti_Current, as drift_particle would leave them
 *  (straight-line motion: MFM gas and KDK/Hermite sinks), without drifting it. Lazy drift leaves
 *  inactive particles at older times, so anything stamped current from P[] must read it this way. */
static double force_predict_to_current(int i, Vec3<MyDouble> &x)
{
    x = P[i].Pos; double h = P[i].KernelRadius;
    if(P[i].Ti_current >= All.Ti_Current) {return h;}
    double dt = get_drift_factor(P[i].Ti_current, All.Ti_Current, i, 0);
    x += P[i].Vel * dt;
#if (HYDRO_FIX_MESH_MOTION > 0)
    if(P[i].Type == 0 && P[i].Mass > 0) {h = DMIN(DMAX(h * exp(drift_divv_factor(i, dt) / NUMDIMS), All.MinKernelRadius), All.MaxKernelRadius);}
#endif
    return h;
}


/* Per-node pieces of force_refresh_node_moments, shared with its incremental variant. */
static void refresh_zero_node(int no)
{
    int k; (void) k;
    /* len is the one geometric field kept across the refresh, and drifting is what widens it to
       cover members that moved since the node was last current; stamping without it loses that
       interval until the next build */
    if(Nodes[no].Ti_current != All.Ti_Current) {force_drift_node(no, All.Ti_Current);}
    unsigned int saved_bitflags = Nodes[no].u.d.bitflags; /* preserve topology flags (TOPLEVEL etc) */
    Nodes[no].u.d.mass = 0;
    Nodes[no].u.d.s = {};
    Nodes[no].GravCost = 0;
    Nodes[no].Ti_current = All.Ti_Current;
    Nodes[no].N_part = 0;
    Nodes[no].maxsoft = 0;
    Nodes[no].u.d.bitflags = saved_bitflags & ((1 << BITFLAG_TOPLEVEL) | (1 << BITFLAG_DEPENDS_ON_LOCAL_ELEMENT) | (1 << BITFLAG_INTERNAL_TOPLEVEL));
    Extnodes[no].vs = {};
    Extnodes[no].hmax = 0;
    Extnodes[no].vmax = 0;
    Extnodes[no].divVmax = 0;
    Extnodes[no].dp = {};
#ifdef SINK_NODE_MOTION_TRACKED
    Extnodes[no].sink_dp = {};
#endif
    Extnodes[no].Ti_lastkicked = All.Ti_Current;
    Extnodes[no].Flag = GlobFlag;
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    Nodes[no].gasmass = 0;
#endif
#ifdef RT_USE_TREECOL_FOR_NH
    {int ks; for(ks=0; ks<TREECOL_NSPECIES; ks++) {Nodes[no].treecol_mass[ks] = 0;}}
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    Nodes[no].cr_injection = 0;
#endif
#ifdef RT_USE_GRAVTREE
    for(k=0;k<N_RT_FREQ_BINS;k++) {Nodes[no].stellar_lum[k]=0;}
#ifdef CHIMES_STELLAR_FLUXES
    for(k=0;k<CHIMES_LOCAL_UV_NBINS;k++) {Nodes[no].chimes_stellar_lum_G0[k]=0; Nodes[no].chimes_stellar_lum_ion[k]=0;}
#endif
#endif
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
    {int kl; for(kl=0;kl<3;kl++) Nodes[no].lum_s[kl] = 0;}
#ifdef TREE_RAY_PI
    Nodes[no].ion_luminosity = 0;
    Nodes[no].neutral_h_mass = 0;
#ifdef TREERAY_PI_HE
    Nodes[no].hei_mass = 0;
    Nodes[no].heii_mass = 0;
#endif
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    Nodes[no].rt_source_lum_s = {};
    Extnodes[no].rt_source_lum_vs = {};
    Extnodes[no].rt_source_lum_dp = {};
#endif
#ifdef SINK_PHOTONMOMENTUM
    Nodes[no].sink_lum = 0;
    Nodes[no].sink_lum_grad = {};
#endif
#ifdef SINK_CALC_DISTANCES
    Nodes[no].sink_mass = 0;
    Nodes[no].sink_pos = {};
#ifdef SINK_NODE_MOTION_TRACKED
    Nodes[no].sink_vel = {};
    Nodes[no].N_SINK = 0;
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
    Nodes[no].MaxFeedbackVel = 0;
#endif
#endif
#ifdef SPECIAL_POINT_MOTION
    Nodes[no].sink_acc = {};
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    Nodes[no].tidal_tensorps_prevstep = {};
#endif
#ifdef DM_SCALARFIELD_SCREENING
    Nodes[no].mass_dm = 0;
    Nodes[no].s_dm = {};
    Extnodes[no].vs_dm = {};
    Extnodes[no].dp_dm = {};
#endif
}

/* add particle i (predicted to now) to the mass-weighted sums of node no */
static void refresh_add_particle(int no, int i)
{
    int k; (void) k;
    struct particle_data *pa = &P[i];
    Vec3<MyDouble> pos; double kernel_now = force_predict_to_current(i, pos); /* lagging members are read at now, not where they were last drifted */
    if(pa->dp[0] != 0 || pa->dp[1] != 0 || pa->dp[2] != 0) {pa->dp = {};} /* its current velocity enters the node here, so the kicks still pending in dp are counted: flushed later by force_update_tree, they would be counted twice (conditional, as in the build) */

    Nodes[no].u.d.mass += pa->Mass;
    Nodes[no].u.d.s += pa->Mass * pos;
    Extnodes[no].vs += pa->Mass * pa->Vel;
    Nodes[no].N_part++;

    MyFloat vmax_p = particle_motion_speed_bound(i);
    if(vmax_p > Extnodes[no].vmax) {Extnodes[no].vmax = vmax_p;}

    double soft_p = ForceSoftening_KernelRadius(i);
    if(soft_p > Nodes[no].maxsoft) {Nodes[no].maxsoft = soft_p;}
#ifdef SINGLE_STAR_SINK_DYNAMICS
    if(pa->Type == 5) {if(P[i].KernelRadius > Nodes[no].maxsoft) {Nodes[no].maxsoft = P[i].KernelRadius;}}
#endif

    if(pa->Type == 0)
    {
        double htmp = DMIN(All.MaxKernelRadius, kernel_now);
        if(htmp > Extnodes[no].hmax) {Extnodes[no].hmax = htmp;}
        if(P[i].Particle_DivVel > Extnodes[no].divVmax) {Extnodes[no].divVmax = P[i].Particle_DivVel;}
    }

#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    if(pa->Type == 0) {Nodes[no].gasmass += pa->Mass;}
#if defined(SINK_ALPHADISK_ACCRETION) && defined(RT_USE_TREECOL_FOR_NH)
    if(pa->Type == 5) {Nodes[no].gasmass += P[i].Sink_Mass_Reservoir;}
#endif
#endif
#ifdef RT_USE_TREECOL_FOR_NH
    {double cm[TREECOL_NSPECIES]; treecol_particle_masses(i, cm); int ks; for(ks=0; ks<TREECOL_NSPECIES; ks++) {Nodes[no].treecol_mass[ks] += cm[ks];}}
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    Nodes[no].cr_injection += cr_get_source_injection_rate(i, P, CellP);
#endif
#ifdef RT_USE_GRAVTREE
    {double lum[N_RT_FREQ_BINS];
#ifdef CHIMES_STELLAR_FLUXES
    double chimes_lum_G0[CHIMES_LOCAL_UV_NBINS], chimes_lum_ion[CHIMES_LOCAL_UV_NBINS];
    int active_check = rt_get_source_luminosity_chimes(i,1,lum,chimes_lum_G0,chimes_lum_ion, P, CellP);
#else
    int active_check = rt_get_source_luminosity(i,1,lum, P, CellP);
#endif
    if(active_check) {
        double l_sum = 0;
        for(k=0;k<N_RT_FREQ_BINS;k++) {Nodes[no].stellar_lum[k] += lum[k]; l_sum += lum[k];}
#ifdef CHIMES_STELLAR_FLUXES
        for(k=0;k<CHIMES_LOCAL_UV_NBINS;k++) {Nodes[no].chimes_stellar_lum_G0[k] += chimes_lum_G0[k]; Nodes[no].chimes_stellar_lum_ion[k] += chimes_lum_ion[k];}
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
        Nodes[no].rt_source_lum_s += l_sum * pos;
        Extnodes[no].rt_source_lum_vs += l_sum * pa->Vel;
#endif
    }}
#endif
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
    {struct stella_pmom sm = stella_particle_node_moments(i);
    for(k=0;k<3;k++) {Nodes[no].lum_s[k] += sm.w_lum * pa->Pos[k];}
#ifdef TREE_RAY_PI
    Nodes[no].ion_luminosity += sm.ion; Nodes[no].neutral_h_mass += sm.nh;
#ifdef TREERAY_PI_HE
    Nodes[no].hei_mass += sm.hei; Nodes[no].heii_mass += sm.heii;
#endif
#endif
    }
#endif
#ifdef SINK_PHOTONMOMENTUM
    if(pa->Type == 5 && pa->Mass > 0) {
        double BHLum = sink_lum_bol(pa->Sink_Mdot, pa->Sink_Mass, i);
        Nodes[no].sink_lum += BHLum;
#if defined(SINK_FOLLOW_ACCRETED_ANGMOM)
        Nodes[no].sink_lum_grad += pa->Sink_Specific_AngMom * BHLum;
#else
        Nodes[no].sink_lum_grad += pa->GradRho * BHLum;
#endif
    }
#endif
#ifdef SINK_CALC_DISTANCES
    if(pa->Type == SPECIAL_POINT_TYPE_FOR_NODE_DISTANCES) {
        Nodes[no].sink_mass += pa->Mass;
        Nodes[no].sink_pos += pa->Mass * pos; /* store as mass-weighted sum, normalize later */
#ifdef SINK_NODE_MOTION_TRACKED
        Nodes[no].N_SINK += 1;
#endif
#ifdef SINK_NODE_MOTION_TRACKED
        Nodes[no].sink_vel += pa->Mass * pa->Vel; /* mass-weighted, normalize later */
#endif
#ifdef SPECIAL_POINT_MOTION
        Nodes[no].sink_acc += pa->Mass * pa->Acc_Total_PrevStep;
#endif
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
        if(pa->MaxFeedbackVel > Nodes[no].MaxFeedbackVel) {Nodes[no].MaxFeedbackVel = pa->MaxFeedbackVel;}
#endif
    }
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    {for(k=0;k<6;k++) {Nodes[no].tidal_tensorps_prevstep.data[k] += pa->Mass * pa->tidal_tensorps_prevstep.data[k];}}
#endif
#ifdef DM_SCALARFIELD_SCREENING
    if(pa->Type != 0) {Nodes[no].mass_dm += pa->Mass; Nodes[no].s_dm += pa->Mass * pos; Extnodes[no].vs_dm += pa->Mass * pa->Vel;}
#endif
}

/* add child node no, still holding mass-weighted sums, into father */
static void refresh_add_child_sums(int father, int no)
{
    int k; (void) k;

    Nodes[father].u.d.mass += Nodes[no].u.d.mass;
    Nodes[father].u.d.s += Nodes[no].u.d.s; /* still mass-weighted position sum */
    Extnodes[father].vs += Extnodes[no].vs;
    Nodes[father].N_part += Nodes[no].N_part;
    if(Extnodes[no].hmax > Extnodes[father].hmax) {Extnodes[father].hmax = Extnodes[no].hmax;}
    if(Extnodes[no].vmax > Extnodes[father].vmax) {Extnodes[father].vmax = Extnodes[no].vmax;}
    if(Extnodes[no].divVmax > Extnodes[father].divVmax) {Extnodes[father].divVmax = Extnodes[no].divVmax;}
    if(Nodes[no].maxsoft > Nodes[father].maxsoft) {Nodes[father].maxsoft = Nodes[no].maxsoft;}
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    Nodes[father].gasmass += Nodes[no].gasmass;
#endif
#ifdef RT_USE_TREECOL_FOR_NH
    {int ks; for(ks=0; ks<TREECOL_NSPECIES; ks++) {Nodes[father].treecol_mass[ks] += Nodes[no].treecol_mass[ks];}}
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    Nodes[father].cr_injection += Nodes[no].cr_injection;
#endif
#ifdef RT_USE_GRAVTREE
    for(k=0;k<N_RT_FREQ_BINS;k++) {Nodes[father].stellar_lum[k] += Nodes[no].stellar_lum[k];}
#ifdef CHIMES_STELLAR_FLUXES
    for(k=0;k<CHIMES_LOCAL_UV_NBINS;k++) {Nodes[father].chimes_stellar_lum_G0[k] += Nodes[no].chimes_stellar_lum_G0[k]; Nodes[father].chimes_stellar_lum_ion[k] += Nodes[no].chimes_stellar_lum_ion[k];}
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    Nodes[father].rt_source_lum_s += Nodes[no].rt_source_lum_s;
    Extnodes[father].rt_source_lum_vs += Extnodes[no].rt_source_lum_vs;
#endif
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
    {int kl; for(kl=0;kl<3;kl++) {Nodes[father].lum_s[kl] += Nodes[no].lum_s[kl];}}
#ifdef TREE_RAY_PI
    Nodes[father].ion_luminosity += Nodes[no].ion_luminosity;
    Nodes[father].neutral_h_mass += Nodes[no].neutral_h_mass;
#ifdef TREERAY_PI_HE
    Nodes[father].hei_mass += Nodes[no].hei_mass;
    Nodes[father].heii_mass += Nodes[no].heii_mass;
#endif
#endif
#endif
#ifdef SINK_PHOTONMOMENTUM
    Nodes[father].sink_lum += Nodes[no].sink_lum;
    Nodes[father].sink_lum_grad += Nodes[no].sink_lum_grad; /* still lum-weighted sum */
#endif
#ifdef SINK_CALC_DISTANCES
    Nodes[father].sink_mass += Nodes[no].sink_mass;
    Nodes[father].sink_pos += Nodes[no].sink_pos; /* propagate mass-weighted sum */
#ifdef SINK_NODE_MOTION_TRACKED
    Nodes[father].N_SINK += Nodes[no].N_SINK;
    Nodes[father].sink_vel += Nodes[no].sink_vel;
#endif
#ifdef SPECIAL_POINT_MOTION
    Nodes[father].sink_acc += Nodes[no].sink_acc;
#endif
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
    if(Nodes[no].sink_mass > 0 && Nodes[no].MaxFeedbackVel > Nodes[father].MaxFeedbackVel) {Nodes[father].MaxFeedbackVel = Nodes[no].MaxFeedbackVel;}
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    {for(k=0;k<6;k++) {Nodes[father].tidal_tensorps_prevstep.data[k] += Nodes[no].tidal_tensorps_prevstep.data[k];}}
#endif
#ifdef DM_SCALARFIELD_SCREENING
    Nodes[father].mass_dm += Nodes[no].mass_dm;
    Nodes[father].s_dm += Nodes[no].s_dm;
    Extnodes[father].vs_dm += Extnodes[no].vs_dm;
#endif
}

/* turn the mass-weighted sums of node no into centres, velocities, etc. */
static void refresh_normalize(int no)
{
    int k; (void) k;
    MyFloat mass = Nodes[no].u.d.mass;
    if(mass > 0) {
        Nodes[no].u.d.s /= mass;
        Extnodes[no].vs /= mass;
    } else {
        Nodes[no].u.d.s = Nodes[no].center;
        Extnodes[no].vs = {};
    }
    if(Nodes[no].N_part > 1) {Nodes[no].u.d.bitflags |= (1 << BITFLAG_MULTIPLEPARTICLES);} else {Nodes[no].u.d.bitflags &= ~(1 << BITFLAG_MULTIPLEPARTICLES);}
#ifdef TREE_MAXSOFT_COVERS_HMAX
    force_node_cover_soft(no); /* maxsoft was taken from the members' kernels as stored, hmax from them predicted to now */
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    {double l_tot=0; for(k=0;k<N_RT_FREQ_BINS;k++) {l_tot += Nodes[no].stellar_lum[k];}
    if(l_tot > 0) {Nodes[no].rt_source_lum_s /= l_tot; Extnodes[no].rt_source_lum_vs /= l_tot;}
    else {Nodes[no].rt_source_lum_s = Nodes[no].center; Extnodes[no].rt_source_lum_vs = {};}}
#endif
#ifdef SINK_PHOTONMOMENTUM
    if(Nodes[no].sink_lum > 0) {Nodes[no].sink_lum_grad /= Nodes[no].sink_lum;} else {Nodes[no].sink_lum_grad = {0,0,1};}
#endif
#ifdef SINK_CALC_DISTANCES
    if(Nodes[no].sink_mass > 0) {
        Nodes[no].sink_pos /= Nodes[no].sink_mass;
#ifdef SINK_NODE_MOTION_TRACKED
        Nodes[no].sink_vel /= Nodes[no].sink_mass;
#endif
#ifdef SPECIAL_POINT_MOTION
        Nodes[no].sink_acc /= Nodes[no].sink_mass;
#endif
    }
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    if(mass > 0) {MyFloat inv_mass = 1.0/(mass+MIN_REAL_NUMBER); for(k=0;k<6;k++) {Nodes[no].tidal_tensorps_prevstep.data[k] *= inv_mass;}}
#endif
#ifdef DM_SCALARFIELD_SCREENING
    if(Nodes[no].mass_dm > 0) {Nodes[no].s_dm /= Nodes[no].mass_dm; Extnodes[no].vs_dm /= Nodes[no].mass_dm;} else {Nodes[no].s_dm = Nodes[no].center; Extnodes[no].vs_dm = {};}
#endif
}

/*! Refresh tree node moments without rebuilding the tree structure. Uses bottom-up accumulation
 *  via Father[] pointers instead of u.suns[] (which are destroyed after the initial tree build
 *  since they share a union with u.d). Nodes are processed from high to low index, which gives
 *  bottom-up order since children are always allocated with higher indices than parents.
 *  Use this when particle properties (mass, type, luminosity) have changed, e.g. after star
 *  formation or sink SN events. It runs mid-step, where inactive particles and the nodes holding
 *  them still sit at older times: the moments are built from members predicted to now, and each
 *  node's box is drifted to now before it is stamped current. */
void force_refresh_node_moments(void)
{
    TreeOpsCount[TREEOPS_REFRESH]++;
    int i, k, no;
    PRINT_STATUS("Refreshing tree node moments (presently allocated=%g MB)", AllocatedBytes / (1024.0 * 1024.0));

    /* Step 1: zero all node moment fields (preserving structural fields: nextnode, sibling, father) */
    for(no = All.MaxPart; no < All.MaxPart + Numnodestree; no++)
    {refresh_zero_node(no);}

    /* Step 2: accumulate particle contributions into their immediate parent nodes.
       Store s as mass-weighted position sum (NOT center of mass yet) for propagation. */
    for(i = 0; i < NumPart; i++)
    {
        no = Father[i];
        if(no < 0) {continue;}
        refresh_add_particle(no, i);
    }

    /* Step 3: propagate node moments bottom-up. Children have higher indices than parents,
       so iterating in reverse order processes children before parents. At this stage s, vs,
       sink_pos, sink_vel, etc. are stored as mass-weighted sums (not yet normalized).
       Top-level nodes do not propagate: their fathers are internal top-level nodes, whose moments
       force_treeupdate_pseudos rebuilds below from their daughters. */
    for(no = All.MaxPart + Numnodestree - 1; no >= All.MaxPart; no--)
    {
        if(Nodes[no].u.d.bitflags & (1 << BITFLAG_TOPLEVEL)) {continue;}
        int father = Nodes[no].u.d.father;
        if(father < All.MaxPart || father >= All.MaxPart + Numnodestree) {continue;} /* root or invalid */
        refresh_add_child_sums(father, no);
    }

    /* Step 4: normalize mass-weighted sums to get actual COM, velocities, etc. Skipped where step 5
       overwrites everything this writes: internal top-level nodes (force_treeupdate_pseudos) and
       top-level leaves of other ranks (force_exchange_pseudodata). */
    for(no = All.MaxPart; no < All.MaxPart + Numnodestree; no++)
    {
        unsigned int bf = Nodes[no].u.d.bitflags;
        if((bf & (1 << BITFLAG_INTERNAL_TOPLEVEL)) || ((bf & (1 << BITFLAG_TOPLEVEL)) && !(bf & (1 << BITFLAG_DEPENDS_ON_LOCAL_ELEMENT)))) {continue;}
        refresh_normalize(no);
    }

#ifdef TREE_REFRESH_INCREMENTAL
    MomentsDirtyNodes.clear(); TreeMomentsDirtyFlag = 0; /* the zero pass above dropped every mark */
#endif
    /* Step 5: sync pseudo-particle data across MPI ranks */
    force_exchange_pseudodata();
    force_treeupdate_pseudos(All.MaxPart);

    PRINT_STATUS(" ..tree node moments refreshed.");
#ifdef TREE_INTEGRITY_AUDITS
    AuditFreshAll = 1;
    force_refresh_audit("refresh");
#endif
}


#ifdef TREE_INTEGRITY_AUDITS
/* STARFORGE-type runs refresh near-every step and the moments re-derivation costs about one
   extra refresh, so sample it -- EXCEPT on the first refresh after a particle-list mutation,
   which must always be audited: a corrupted Father[] shows up as a moment mismatch right
   here, and a pure count-stride can let the corruption reach the dynamics first. The cheap
   exactly-once topology walk runs every time. Builds (rarer) always audit fully. The moments
   audit is collective and the pending flag rank-local, so the decision is reduced; the stride
   counter is rank-uniform, as refreshes are. */
static void force_refresh_audit(const char *tag)
{
    static int refresh_audit_counter = 0;
    int audit_moments_now = ((++refresh_audit_counter % 8) == 0) || TreeAuditMomentsPending, audit_all;
    MPI_Allreduce(&audit_moments_now, &audit_all, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    TreeAuditMomentsPending = 0;
    force_tree_full_audit(audit_all, tag);
    if(audit_all) {force_tree_geometry_audit(tag);}
}
#endif


/*! Refresh the moments if any rank flagged them stale (rank-uniform decision); called before every gravity
 *  evaluation that walks the standing tree. */
void force_refresh_moments_if_stale(void)
{
#ifndef TREE_REFRESH_INCREMENTAL
    int TreeMomentsStaleFlag_global;
    MPI_Allreduce(&TreeMomentsStaleFlag, &TreeMomentsStaleFlag_global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(TreeMomentsStaleFlag_global)
    {
        CPU_Step[CPU_MISC] += measure_time();
        force_refresh_node_moments();
        CPU_Step[CPU_TREEBUILD] += measure_time();
        TreeMomentsStaleFlag = 0;
    }
#else
    int loc[2] = {TreeMomentsStaleFlag, TreeMomentsDirtyFlag}, glob[2];
    MPI_Allreduce(loc, glob, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(glob[0] || glob[1])
    {
        CPU_Step[CPU_MISC] += measure_time();
        if(glob[0]) {force_refresh_node_moments();} else {force_refresh_node_moments_incremental();}
        CPU_Step[CPU_TREEBUILD] += measure_time();
        TreeMomentsStaleFlag = 0;
    }
#endif
}


#ifdef TREE_REFRESH_INCREMENTAL
/* Incremental moments refresh. The full refresh re-derives every node, and the top tree (replicated on every rank,
   growing with the total particle count) makes that, and the exchange of every top-level leaf, the dominant cost of
   a small step at high rank counts. Here only marked nodes are re-derived: the ancestors (up to the top-level leaf)
   of particles whose mass or membership changed -- force_mark_moments_dirty() at insertion and elimination -- and of
   every local sink, whose mass, luminosity and motion change continuously. Changed top-level leaves are exchanged,
   and only their internal top-level ancestors rebuilt. Every other node keeps its drifted and kicked moments, the
   state it would have had without a refresh, so results differ from the full refresh at the level of that state. */

void force_mark_moments_dirty(int i)
{
    if(MomentsDirtyBuild != TreeOpsCount[TREEOPS_BUILD]) {MomentsDirtyNodes.clear(); MomentsDirtyBuild = TreeOpsCount[TREEOPS_BUILD];} /* marks of a freed tree */
    TreeMomentsDirtyFlag = 1;
    int no = Father[i];
    while(no >= All.MaxPart && no < All.MaxPart + Numnodestree)
    {
        if(Nodes[no].u.d.bitflags & (1 << BITFLAG_MOMENTS_DIRTY)) {break;}
        Nodes[no].u.d.bitflags |= (1 << BITFLAG_MOMENTS_DIRTY);
        MomentsDirtyNodes.push_back(no);
        if(Nodes[no].u.d.bitflags & (1 << BITFLAG_TOPLEVEL)) {break;} /* internal top-level ancestors are rebuilt after the leaf exchange */
        no = Nodes[no].u.d.father;
    }
    if(Father[i] < 0) {TreeMomentsStaleFlag = 1;} /* not in the tree: only a full refresh is sure to account for it */
}

/* add a child node whose moments are normalized (not re-derived in this pass) to the mass-weighted sums of father,
   as force_treeupdate_pseudos combines daughters */
static void refresh_add_child_normalized(int father, int no)
{
    MyFloat m = Nodes[no].u.d.mass;
    Nodes[father].u.d.mass += m;
    Nodes[father].u.d.s += m * Nodes[no].u.d.s;
    Extnodes[father].vs += m * Extnodes[no].vs;
    if(m > 0) {Nodes[father].N_part += Nodes[no].N_part;}
    if(Extnodes[no].hmax > Extnodes[father].hmax) {Extnodes[father].hmax = Extnodes[no].hmax;}
    if(Extnodes[no].vmax > Extnodes[father].vmax) {Extnodes[father].vmax = Extnodes[no].vmax;}
    if(Extnodes[no].divVmax > Extnodes[father].divVmax) {Extnodes[father].divVmax = Extnodes[no].divVmax;}
    if(Nodes[no].maxsoft > Nodes[father].maxsoft) {Nodes[father].maxsoft = Nodes[no].maxsoft;}
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    Nodes[father].gasmass += Nodes[no].gasmass;
#endif
#ifdef RT_USE_TREECOL_FOR_NH
    {int ks; for(ks=0; ks<TREECOL_NSPECIES; ks++) {Nodes[father].treecol_mass[ks] += Nodes[no].treecol_mass[ks];}}
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    Nodes[father].cr_injection += Nodes[no].cr_injection;
#endif
#ifdef RT_USE_GRAVTREE
    {int k; double l_tot = 0; for(k=0;k<N_RT_FREQ_BINS;k++) {Nodes[father].stellar_lum[k] += Nodes[no].stellar_lum[k]; l_tot += Nodes[no].stellar_lum[k];}
#ifdef CHIMES_STELLAR_FLUXES
    for(k=0;k<CHIMES_LOCAL_UV_NBINS;k++) {Nodes[father].chimes_stellar_lum_G0[k] += Nodes[no].chimes_stellar_lum_G0[k]; Nodes[father].chimes_stellar_lum_ion[k] += Nodes[no].chimes_stellar_lum_ion[k];}
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    Nodes[father].rt_source_lum_s += l_tot * Nodes[no].rt_source_lum_s;
    Extnodes[father].rt_source_lum_vs += l_tot * Extnodes[no].rt_source_lum_vs;
#endif
    (void) l_tot;}
#endif
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
    {int kl; for(kl=0;kl<3;kl++) {Nodes[father].lum_s[kl] += Nodes[no].lum_s[kl];}}
#ifdef TREE_RAY_PI
    Nodes[father].ion_luminosity += Nodes[no].ion_luminosity;
    Nodes[father].neutral_h_mass += Nodes[no].neutral_h_mass;
#ifdef TREERAY_PI_HE
    Nodes[father].hei_mass += Nodes[no].hei_mass;
    Nodes[father].heii_mass += Nodes[no].heii_mass;
#endif
#endif
#endif
#ifdef SINK_PHOTONMOMENTUM
    Nodes[father].sink_lum += Nodes[no].sink_lum;
    Nodes[father].sink_lum_grad += Nodes[no].sink_lum * Nodes[no].sink_lum_grad;
#endif
#ifdef SINK_CALC_DISTANCES
    Nodes[father].sink_mass += Nodes[no].sink_mass;
    Nodes[father].sink_pos += Nodes[no].sink_mass * Nodes[no].sink_pos;
#ifdef SINK_NODE_MOTION_TRACKED
    Nodes[father].N_SINK += Nodes[no].N_SINK;
    Nodes[father].sink_vel += Nodes[no].sink_mass * Nodes[no].sink_vel;
#ifdef SPECIAL_POINT_MOTION
    Nodes[father].sink_acc += Nodes[no].sink_mass * Nodes[no].sink_acc;
#endif
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
    if(Nodes[no].sink_mass > 0 && Nodes[no].MaxFeedbackVel > Nodes[father].MaxFeedbackVel) {Nodes[father].MaxFeedbackVel = Nodes[no].MaxFeedbackVel;}
#endif
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    {int k; for(k=0;k<6;k++) {Nodes[father].tidal_tensorps_prevstep.data[k] += m * Nodes[no].tidal_tensorps_prevstep.data[k];}}
#endif
#ifdef DM_SCALARFIELD_SCREENING
    Nodes[father].mass_dm += Nodes[no].mass_dm;
    Nodes[father].s_dm += Nodes[no].mass_dm * Nodes[no].s_dm;
    Extnodes[father].vs_dm += Nodes[no].mass_dm * Extnodes[no].vs_dm;
#endif
}

/* a node whose moments were just overwritten (re-derived, or received from its owner) is current, with nothing pending */
static void refresh_stamp_current(int no)
{
    Nodes[no].Ti_current = All.Ti_Current;
    Extnodes[no].dp = {};
#ifdef SINK_NODE_MOTION_TRACKED
    Extnodes[no].sink_dp = {};
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    Extnodes[no].rt_source_lum_dp = {};
#endif
#ifdef DM_SCALARFIELD_SCREENING
    Extnodes[no].dp_dm = {};
#endif
    Extnodes[no].Ti_lastkicked = All.Ti_Current;
    Extnodes[no].Flag = GlobFlag;
    Nodes[no].u.d.bitflags &= ~(1 << BITFLAG_NODEHASBEENKICKED);
}

static void force_refresh_node_moments_incremental(void)
{
    TreeOpsCount[TREEOPS_REFRESH]++;
    int i, n, no, p;
    if(MomentsDirtyBuild != TreeOpsCount[TREEOPS_BUILD]) {MomentsDirtyNodes.clear(); MomentsDirtyBuild = TreeOpsCount[TREEOPS_BUILD];}
    for(i = N_gas; i < NumPart; i++) {if(P[i].Type == 5) {force_mark_moments_dirty(i);}} /* the gas block [0,N_gas) holds no sinks */
    /* 1. re-derive the marked local nodes, children (higher indices) before parents */
    std::vector<int> &D = MomentsDirtyNodes;
    std::sort(D.begin(), D.end(), [](int a, int b) {return a > b;});
    for(int f : D)
    {
        refresh_zero_node(f);
        Nodes[f].u.d.bitflags |= (1 << BITFLAG_MOMENTS_DIRTY); /* refresh_zero_node keeps only the topology bits */
        for(p = Nodes[f].u.d.nextnode; p >= 0 && p != Nodes[f].u.d.sibling;)
        {
            if(p < All.MaxPart) {if(Father[p] == f) {refresh_add_particle(f, p);} p = Nextnode[p];}
            else if(p < All.MaxPart + MaxNodes)
            {
                if(Nodes[p].u.d.bitflags & (1 << BITFLAG_MOMENTS_DIRTY)) {refresh_add_child_sums(f, p);} /* re-derived above, sums not yet normalized */
                else {force_drift_node(p, All.Ti_Current); refresh_add_child_normalized(f, p);}
                p = Nodes[p].u.d.sibling;
            }
            else {p = Nextnode[p - MaxNodes];}
        }
    }
    for(int f : D) {refresh_normalize(f); refresh_stamp_current(f);}
#ifdef TREE_INTEGRITY_AUDITS
    AuditFreshAll = 0; AuditNodeFresh.assign(Numnodestree, 0);
    for(int f : D) {AuditNodeFresh[f - All.MaxPart] = 1;}
#endif
    /* 2. send the re-derived top-level leaves of this rank to every rank */
    std::vector<int> leaves;
    for(int m = 0; m < DomainSegmentsPerTask; m++)
        for(i = DomainStartList[ThisTask * DomainSegmentsPerTask + m]; i <= DomainEndList[ThisTask * DomainSegmentsPerTask + m]; i++)
            {if(Nodes[DomainNodeIndex[i]].u.d.bitflags & (1 << BITFLAG_MOMENTS_DIRTY)) {leaves.push_back(i);}}
    struct leaf_msg {int leaf; struct DomainNODE dm;};
    int nloc = (int) leaves.size(), ntot = 0;
    std::vector<int> counts(NTask), offs(NTask);
    MPI_Allgather(&nloc, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    for(n = 0; n < NTask; n++) {offs[n] = ntot * (int) sizeof(leaf_msg); ntot += counts[n]; counts[n] *= (int) sizeof(leaf_msg);}
    std::vector<leaf_msg> all(IMAX(ntot, 1));
    for(n = 0; n < nloc; n++) {leaf_msg &lm = all[offs[ThisTask] / sizeof(leaf_msg) + n]; memset(&lm, 0, sizeof(lm)); lm.leaf = leaves[n]; domainnode_pack(&lm.dm, DomainNodeIndex[leaves[n]]);}
    MPI_Allgatherv(MPI_IN_PLACE, counts[ThisTask], MPI_BYTE, all.data(), counts.data(), offs.data(), MPI_BYTE, MPI_COMM_WORLD);
    /* 3. install the other ranks' leaves; mark every changed leaf's internal top-level ancestors */
    std::vector<int> internal;
    for(n = 0; n < ntot; n++)
    {
        no = DomainNodeIndex[all[n].leaf];
        if(DomainTask[all[n].leaf] != ThisTask)
        {
            force_drift_node(no, All.Ti_Current); /* widens len over the interval, as the full refresh does */
            domainnode_unpack(&all[n].dm, no);
            refresh_stamp_current(no);
#ifdef TREE_INTEGRITY_AUDITS
            AuditNodeFresh[no - All.MaxPart] = 1;
#endif
        }
        for(p = Nodes[no].u.d.father; p >= 0; p = Nodes[p].u.d.father)
        {
            if(Nodes[p].u.d.bitflags & (1 << BITFLAG_MOMENTS_DIRTY)) {break;}
            Nodes[p].u.d.bitflags |= (1 << BITFLAG_MOMENTS_DIRTY); internal.push_back(p);
        }
    }
    /* 4. rebuild those from their daughters, deepest first, every daughter brought to now */
    std::sort(internal.begin(), internal.end(), [](int a, int b) {return a > b;});
    force_treeupdate_pseudos_norecurse = 1;
    for(int f : internal)
    {
        force_drift_node(f, All.Ti_Current);
        for(p = Nodes[f].u.d.nextnode, n = 0; n < 8; n++) {force_drift_node(p, All.Ti_Current); p = Nodes[p].u.d.sibling;}
        force_treeupdate_pseudos(f);
        refresh_stamp_current(f);
#ifdef TREE_INTEGRITY_AUDITS
        AuditNodeFresh[f - All.MaxPart] = 1;
#endif
    }
    force_treeupdate_pseudos_norecurse = 0;
    for(int f : internal) {Nodes[f].u.d.bitflags &= ~(1 << BITFLAG_MOMENTS_DIRTY);}
    for(int f : D) {Nodes[f].u.d.bitflags &= ~(1 << BITFLAG_MOMENTS_DIRTY);}
    D.clear();
    TreeMomentsDirtyFlag = 0;
#ifdef TREE_INTEGRITY_AUDITS
    force_refresh_audit("refresh_incremental"); /* every node is checked against a full re-derivation, the carried ones included */
#endif
}
#endif


/*! Entry check for every consumer that walks the STANDING tree without first offering to rebuild
 *  it. TreeReconstructFlag set here means the particle list changed (rearrange, spawn, fof, ...)
 *  and nothing has rebuilt since: the threading still points at vacated or stale slots, so the
 *  walk's neighbour set or forces are wrong. The rebuild cannot be done here -- it is not
 *  escape-safe mid-step and would reorder slots under a caller that may hold indices -- so this
 *  only reports: a warning once per rank and a cpu.txt counter, fatal under the audits. The
 *  protocol answer is upstream: either maintain the tree through the mutation or rebuild before
 *  the next walk. The flag is rank-uniform by protocol, so the fatal path cannot desync ranks. */
void force_tree_check_walkable(const char *tag)
{
    if(!TreeReconstructFlag) {return;}
    TreeOpsCount[TREEOPS_CONDEMNED_WALK]++;
    static int reported = 0;
    if(!reported)
    {
        reported = 1;
        printf("WARNING task %d [%s]: tree walk started on a CONDEMNED tree (TreeReconstructFlag set, no rebuild since the particle list changed). Its results can be wrong; further occurrences are counted as condemned_walk in cpu.txt.\n", ThisTask, tag);
        fflush(stdout);
    }
#ifdef TREE_INTEGRITY_AUDITS
    endrun(91572);
#endif
}

/*! Tier-0 (always-on) walk-threading validator. Runs only when a maintained rearrange noted a
 *  change (TreeWalkValidatePending); costs nothing otherwise. Walks the Nextnode threading from
 *  the root exactly as the gravity/neighbour walks will, counts the local particles it can reach,
 *  and bounds the iteration so a cycle cannot hang it. On failure it WARNS and condemns the tree
 *  (TreeReconstructFlag -- self-healing at the next ladder, whose reduce uniformizes the local
 *  raise); the current step's walk still proceeds, matching the warn-don't-abort philosophy of
 *  the root-count check. Under TREE_INTEGRITY_AUDITS a failure is fatal instead. */
/* Where the maintained rearranges edited the threading since the last validation: the subtrees each local edit stayed
   inside, the slots whose particle moved, and whether any edit had to walk the whole tree. */
static std::vector<int> TreeEditRoots, TreeEditSlots;
static int TreeEditGlobal = 0;
void tree_edit_note_local(int root) {TreeEditRoots.push_back(root);}
void tree_edit_note_slot(int i) {TreeEditSlots.push_back(i);}
void tree_edit_note_global(void) {TreeEditGlobal = 1;}
static void tree_edits_clear(void) {TreeEditRoots.clear(); TreeEditSlots.clear(); TreeEditGlobal = 0;}

/* force_validate_tree_links for edits that all stayed inside known subtrees: the same Father-vs-threading check over
   those subtrees only, plus reachability of every moved slot whose parent lies in one. Returns 0 on failure. */
static int force_validate_tree_links_local(void)
{
    std::vector<int> &R = TreeEditRoots;
    std::sort(R.begin(), R.end()); R.erase(std::unique(R.begin(), R.end()), R.end());
    std::vector<int> reached;
    long long bound = (long long) NumPart + Numnodestree + NTopleaves + 64;
    std::vector<int> nstack, sstack;
    for(int r : R)
    {
        if(r < All.MaxPart || r >= All.MaxPart + MaxNodes) {return 0;}
        int end = Nodes[r].u.d.sibling, no = Nodes[r].u.d.nextnode; long long iter = 0;
        nstack.assign(1, r); sstack.assign(1, end);
        while(no >= 0 && no != end && iter < bound)
        {
            iter++;
            while(nstack.size() > 1 && no == sstack.back()) {nstack.pop_back(); sstack.pop_back();}
            if(no < All.MaxPart) {if(Father[no] != nstack.back()) {return 0;} reached.push_back(no); no = Nextnode[no];}
            else if(no < All.MaxPart + MaxNodes)
            {
                if(Nodes[no].u.d.father != nstack.back()) {return 0;}
                nstack.push_back(no); sstack.push_back(Nodes[no].u.d.sibling);
                no = Nodes[no].u.d.nextnode;
            }
            else {return 0;} /* a pseudo-particle inside a local subtree */
        }
        if(iter >= bound) {return 0;}
    }
    std::sort(reached.begin(), reached.end());
    for(int i : TreeEditSlots)
    {
        if(i < 0 || i >= NumPart) {continue;} /* vacated */
        int in_edited = 0;
        for(int a = Father[i]; a >= All.MaxPart && a < All.MaxPart + MaxNodes; a = Nodes[a].u.d.father)
            {if(std::binary_search(R.begin(), R.end(), a)) {in_edited = 1; break;}}
        if(in_edited && !std::binary_search(reached.begin(), reached.end(), i)) {return 0;}
    }
    return 1;
}

void force_validate_tree_links(const char *tag)
{
    if(!TreeWalkValidatePending) {return;}
    TreeWalkValidatePending = 0;
    if(Numnodestree <= 0) {tree_edits_clear(); return;} /* no standing tree */
    /* every edit stayed inside known subtrees: check those, not the whole tree (the whole-tree walk was a
       serial cost on the editing rank that every other rank waited for at the next collective) */
    const int local_ok = !TreeEditGlobal && !TreeEditRoots.empty() && force_validate_tree_links_local();
    tree_edits_clear();
#ifdef TREE_INTEGRITY_AUDITS
    (void) local_ok; /* audits: the whole-tree check below still runs, and is fatal if the local one passed a bad tree */
#else
    if(local_ok) {return;}
#endif
    long long nvisit = 0, iter = 0, bound = (long long) NumPart + Numnodestree + NTopleaves + 64;
    /* parent stack: cross-check Father[]/u.d.father against the threading. The walk links and the
       Father pointers are maintained by the same mutation code but are independent structures --
       divergence is the signature of a partial update, and everything downstream that climbs
       Father (moment refresh included) silently follows the wrong pointer. */
    int *nstack = (int *) mymalloc("tree_validate_nstack", 2 * ((size_t) Numnodestree + 2) * sizeof(int));
    int *sstack = nstack + Numnodestree + 2, ntop = 0, diverged = 0;
    int no = All.MaxPart;
    while(no >= 0 && iter < bound)
    {
        iter++;
        while(ntop > 0 && no == sstack[ntop - 1]) {ntop--;} /* walk left the top subtree(s) */
        if(no < All.MaxPart)
        {
            if(ntop > 0 && Father[no] != nstack[ntop - 1]) {diverged = 1; break;}
            nvisit++; no = Nextnode[no];
        }
        else if(no < All.MaxPart + MaxNodes)
        {
            if(Nodes[no].u.d.father != ((ntop > 0) ? nstack[ntop - 1] : -1)) {diverged = 1; break;}
            if(ntop >= Numnodestree + 2) {diverged = 1; break;}
            nstack[ntop] = no; sstack[ntop] = Nodes[no].u.d.sibling; ntop++;
            no = Nodes[no].u.d.nextnode;
        }
        else {no = Nextnode[no - MaxNodes];}
    }
    myfree(nstack);
    if(iter >= bound || diverged || nvisit != (long long) NumPart)
    {
        printf("WARNING task %d [%s]: tree-link validation failed: reached %lld of NumPart=%d local particles%s%s. Condemning the tree for rebuild.\n",
               ThisTask, tag, nvisit, NumPart, (iter >= bound) ? " (iteration bound hit: cycle in the threading?)" : "",
               diverged ? " (Father pointers diverge from the walk threading)" : "");
        fflush(stdout);
        TreeReconstructFlag = 1;
#ifdef TREE_INTEGRITY_AUDITS
        endrun(91570);
#endif
    }
}


#ifdef TREE_INTEGRITY_AUDITS
/*! Tier-1 deep audit (TREE_INTEGRITY_AUDITS builds only; fatal). Verifies:
 *  (a) every local particle is reachable from the root exactly once via the Nextnode threading,
 *      with in-range indices and no cycle;
 *  (b) every Father[] entry is -1 or a valid node index;
 *  (c) with audit_moments (only immediately after a build or a moments refresh; COLLECTIVE, so
 *      audit_moments must be rank-uniform): force_tree_moments_audit, every node's moments against a
 *      re-derivation from the particles, the top level included. A wrong Father shows up there as a
 *      node-mass mismatch, so it doubles as the Father-consistency check.
 *  Failures are fatal with a tagged report. */
void force_tree_full_audit(int audit_moments, const char *tag)
{
    if(Numnodestree <= 0) {return;}
    int i, fail = 0;
    char *visited = (char *) mymalloc("tree_audit_visited", (size_t) NumPart * sizeof(char));
    memset(visited, 0, (size_t) NumPart * sizeof(char));
    long long iter = 0, bound = (long long) NumPart + Numnodestree + NTopleaves + 64;
    /* parent stack: verify Father[]/u.d.father against the walk threading itself. Without this the
       moments re-derivation below is circular -- it climbs the same Father chain the refresh does,
       so a corrupted Father gives stored and re-derived moments the same wrong answer. */
    int *nstack = (int *) mymalloc("tree_audit_nstack", 2 * ((size_t) Numnodestree + 2) * sizeof(int));
    int *sstack = nstack + Numnodestree + 2, ntop = 0;
    int no = All.MaxPart;
    while(no >= 0 && iter < bound)
    {
        iter++;
        while(ntop > 0 && no == sstack[ntop - 1]) {ntop--;} /* walk left the top subtree(s) */
        if(no < All.MaxPart)
        {
            if(no >= NumPart) {printf("TREE-AUDIT task %d [%s]: walk reached particle index %d >= NumPart=%d\n", ThisTask, tag, no, NumPart); fail = 1; break;}
            if(visited[no]) {printf("TREE-AUDIT task %d [%s]: particle %d visited twice (threading loop)\n", ThisTask, tag, no); fail = 1; break;}
            if(ntop > 0 && Father[no] != nstack[ntop - 1])
            {printf("TREE-AUDIT task %d [%s]: particle %d chained under node %d but Father=%d (threading/Father divergence)\n", ThisTask, tag, no, nstack[ntop - 1], Father[no]); fail = 1; break;}
            visited[no] = 1; no = Nextnode[no];
        }
        else if(no < All.MaxPart + MaxNodes)
        {
            int fwant = (ntop > 0) ? nstack[ntop - 1] : -1;
            if(Nodes[no].u.d.father != fwant)
            {printf("TREE-AUDIT task %d [%s]: node %d threaded under %d but u.d.father=%d\n", ThisTask, tag, no, fwant, Nodes[no].u.d.father); fail = 1; break;}
            if(ntop >= Numnodestree + 2) {printf("TREE-AUDIT task %d [%s]: parent stack overflow at node %d\n", ThisTask, tag, no); fail = 1; break;}
            nstack[ntop] = no; sstack[ntop] = Nodes[no].u.d.sibling; ntop++;
            no = Nodes[no].u.d.nextnode;
        }
        else {no = Nextnode[no - MaxNodes];}
    }
    if(iter >= bound) {printf("TREE-AUDIT task %d [%s]: iteration bound hit -- cycle in the walk threading\n", ThisTask, tag); fail = 1;}
    if(!fail)
    {
        long long nmiss = 0;
        for(i = 0; i < NumPart; i++)
        {
            if(!visited[i]) {if(nmiss < 8) {printf("TREE-AUDIT task %d [%s]: particle %d (Type=%d Mass=%g Father=%d) unreachable from root\n", ThisTask, tag, i, P[i].Type, P[i].Mass, Father[i]);} nmiss++;}
            int f = Father[i];
            if(f != -1 && (f < All.MaxPart || f >= All.MaxPart + Numnodestree)) {printf("TREE-AUDIT task %d [%s]: particle %d has invalid Father=%d\n", ThisTask, tag, i, f); fail = 1;}
        }
        if(nmiss) {printf("TREE-AUDIT task %d [%s]: %lld particles unreachable\n", ThisTask, tag, nmiss); fail = 1;}
    }
    myfree(nstack);
    myfree(visited);
    if(fail) {endrun(91571);}
    if(audit_moments) {force_tree_moments_audit(tag);} /* collective: callers pass a rank-uniform audit_moments */
}


/*! Tier-1 moments audit (TREE_INTEGRITY_AUDITS builds; COLLECTIVE). Runs right after a whole-tree build or
 *  a moments refresh, full or incremental, and compares every node -- the top level included -- with a
 *  re-derivation from the particles (predicted to now) through the Father chains. The top-level nodes'
 *  sums are reduced over all ranks, so the pseudo-particle exchange and the top-level combine are checked
 *  along with the local trees.
 *  (a) Time-independent quantities, fatal: N_part; mass; with the options gasmass, sink_mass, N_SINK.
 *      Integers must match exactly (N_part within the zero-mass members, which the build and the refresh
 *      count differently). The floating-point sums are summed in a different order by the build, the full
 *      refresh, the incremental refresh and this audit, so bitwise agreement is not available; "exact" is
 *      the worst-case rounding of two summations of the same n non-negative terms, 2(n-1) unit roundoffs
 *      of the total, taken with margin. Where no arithmetic intervenes the match is bitwise: a remote copy
 *      of a top-level leaf against its owner's (a byte copy). An internal top-level node must equal the
 *      combine of its daughters as force_treeupdate_pseudos forms it (N_part exactly; mass within the
 *      rounding of eight terms, since -ffast-math may reassociate).
 *  (b) Drifted quantities. A node whose whole subtree was derived at this refresh ("fresh": every node
 *      after a build or a full refresh) must have its centre of mass, mass-weighted velocity, and sink
 *      position and velocity at the members' values to rounding, fatal. Velocities are compared net of
 *      the members' kicks still pending in dp, which the nodes receive only at the next tree update. A node an incremental refresh
 *      carried over (or rebuilt from carried children) keeps the lazily drifted and kicked state. Its
 *      centre of mass and the members' both move at most at the node's motion bound vmax, so their
 *      separation can grow at most at 2 vmax -- exactly the rate at which drift widens len -- so the
 *      offset may not exceed the widening len has accumulated since the build (fatal); the worst carried
 *      offsets go to cpu.txt. hmax must cover every member's predicted kernel (fatal). maxsoft must cover
 *      every member's softening as stored (fatal): what the build and the full refresh derive it from. Its
 *      coverage of the softening predicted to now, which the walk reads after drifting a leaf, and vmax
 *      coverage are counted only: neither path derives maxsoft from predicted kernels, and a vmax raise made
 *      in a threaded loop reaches the other ranks' top-level copies at the next flush.
 *  Box containment is force_tree_geometry_audit's. */
long long TreeMomAuditCount = 0, TreeMomAuditCarried = 0, TreeMomAuditVmaxShort = 0, TreeMomAuditSoftShort = 0;
double TreeMomAuditWorstCOM = 0, TreeMomAuditWorstCOMWiden = 0, TreeMomAuditWorstDV = 0, TreeMomAuditWorstVmaxShort = 0, TreeMomAuditWorstSoftShort = 0;
enum {MA_M = 0, MA_MX = 1, MA_MV = 4, MA_GASM = 7, MA_SINKM = 8, MA_SMX = 9, MA_SMV = 12, MA_OWN_M = 15, MA_OWN_SINKM = 16, MA_NSUM = 17};
enum {MA_N = 0, MA_NZERO, MA_NSINK, MA_OWN_N, MA_OWN_NSINK, MA_NI};
enum {MA_HMAX = 0, MA_VMAX, MA_VABS, MA_SOFT, MA_SOFTP, MA_NMAX};
/* Whether offsets from node no's centre are taken as nearest images. The build and the refresh sum each member
   at its stored coordinate. A node at least as wide as the box (the root: its length is the padded particle
   extent, and its centre moves only at a full decomposition, while positions are also wrapped without one) can
   hold both images of a point, and a member more than half a box from the centre would be counted at the other
   one; offsets from such a node are taken as stored. */
static inline int moments_audit_nearest_image(int no)
{
#ifdef BOX_PERIODIC
    return Nodes[no].len < DMIN(boxSize_X, DMIN(boxSize_Y, boxSize_Z));
#else
    (void) no; return 1;
#endif
}
static void force_tree_moments_audit(const char *tag)
{
    double xtmp, ytmp, ztmp; (void) xtmp; (void) ytmp; (void) ztmp; /* scratch for the periodic macros */
    int nn = Numnodestree, ntop = NTopnodes, i, k, no, nbad = 0;
    const double eps = std::numeric_limits<MyFloat>::epsilon();
    double *ds = (double *) mymalloc("mom_audit_ds", (size_t) nn * MA_NSUM * sizeof(double));
    long long *is = (long long *) mymalloc("mom_audit_is", (size_t) nn * MA_NI * sizeof(long long));
    double *dm = (double *) mymalloc("mom_audit_dm", (size_t) nn * MA_NMAX * sizeof(double));
    double *lo = (double *) mymalloc("mom_audit_lo", (size_t) nn * sizeof(double));
    int *leaf_of = (int *) mymalloc("mom_audit_leaf", (size_t) IMAX(ntop, 1) * sizeof(int));
    int *deep = (int *) mymalloc("mom_audit_deep", (size_t) nn * sizeof(int));
    double *cmin = (double *) mymalloc("mom_audit_cmin", (size_t) 6 * IMAX(ntop, 1) * sizeof(double)), *cmax = cmin + 3 * (size_t) IMAX(ntop, 1);
    memset(ds, 0, (size_t) nn * MA_NSUM * sizeof(double)); memset(is, 0, (size_t) nn * MA_NI * sizeof(long long)); memset(dm, 0, (size_t) nn * MA_NMAX * sizeof(double));
#define MOM_AUDIT_FAIL(...) do {if(nbad < 12) {printf("TREE-MOMENTS-AUDIT task %d [%s] t=%.10g: ", ThisTask, tag, All.Time); printf(__VA_ARGS__); printf("\n");} nbad++;} while(0)

    /* the top tree: the first NTopnodes nodes, identical on every rank */
    for(no = All.MaxPart; no < All.MaxPart + nn; no++)
    {
        int is_top = (Nodes[no].u.d.bitflags & (1 << BITFLAG_TOPLEVEL)) ? 1 : 0;
        if(is_top != (no < All.MaxPart + ntop)) {MOM_AUDIT_FAIL("node %d top-level flag %d, but the top tree is nodes %d..%d", no, is_top, All.MaxPart, All.MaxPart + ntop - 1);}
    }
    for(no = 0; no < ntop; no++) {leaf_of[no] = -1; for(k = 0; k < 3; k++) {cmin[3 * no + k] = cmax[3 * no + k] = Nodes[All.MaxPart + no].center[k];}}
    for(i = 0; i < NTopleaves; i++) {int o = DomainNodeIndex[i] - All.MaxPart; if(o >= 0 && o < ntop) {leaf_of[o] = i;} else {MOM_AUDIT_FAIL("top-level leaf %d at node %d outside the top tree", i, DomainNodeIndex[i]);}}

    /* node lengths before any drift widening, from the build's root length */
    for(no = All.MaxPart; no < All.MaxPart + nn; no++)
    {
        int f = Nodes[no].u.d.father, o = no - All.MaxPart;
        if(no == All.MaxPart) {lo[o] = AuditBuildRootLen;}
        else if(f >= All.MaxPart && f < no) {lo[o] = 0.5 * lo[f - All.MaxPart];}
        else {lo[o] = 0; MOM_AUDIT_FAIL("node %d has father %d, not a lower node index", no, f);}
    }

    /* fresh down to the leaves: derived at this refresh, and so is every child (reduced over ranks at the top) */
    for(no = 0; no < nn; no++) {deep[no] = AuditFreshAll || (no < (int) AuditNodeFresh.size() && AuditNodeFresh[no]);}
    for(i = 0; i < NumPart; i++) {(void) i;} /* particles are always current inputs */
    for(no = All.MaxPart + nn - 1; no > All.MaxPart; no--) {int f = Nodes[no].u.d.father; if(!deep[no - All.MaxPart] && f >= All.MaxPart && f < All.MaxPart + nn) {deep[f - All.MaxPart] = 0;}}

    /* local re-derivation through the Father chains */
    for(i = 0; i < NumPart; i++)
    {
        int f = Father[i];
        if(f < All.MaxPart || f >= All.MaxPart + nn) {continue;}
        Vec3<MyDouble> x; double h = force_predict_to_current(i, x);
        double m = P[i].Mass, vabs = 0, soft = ForceSoftening_KernelRadius(i), gm = 0;
        for(k = 0; k < 3; k++) {vabs = DMAX(vabs, fabs(P[i].Vel[k]));}
#ifdef SINGLE_STAR_SINK_DYNAMICS
        if(P[i].Type == 5 && P[i].KernelRadius > soft) {soft = P[i].KernelRadius;}
#endif
        double softp = soft; /* ... and as the gravity walk reads it: it drifts a leaf member before taking its softening */
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) && !defined(ADAPTIVE_GRAVSOFT_FORALL)
#ifdef ADAPTIVE_GRAVSOFT_MAX_SOFT_HARD_LIMIT
        if(P[i].Type == 0) {softp = DMIN(h, ADAPTIVE_GRAVSOFT_MAX_SOFT_HARD_LIMIT/All.cf_atime);}
#else
        if(P[i].Type == 0) {softp = h;}
#endif
#endif
        double hk = (P[i].Type == 0) ? DMIN(All.MaxKernelRadius, h) : 0, vb = particle_motion_speed_bound(i);
        int is_sink = 0;
#ifdef SINK_CALC_DISTANCES
        is_sink = (P[i].Type == SPECIAL_POINT_TYPE_FOR_NODE_DISTANCES);
#endif
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
        if(P[i].Type == 0) {gm = m;}
#if defined(SINK_ALPHADISK_ACCRETION) && defined(RT_USE_TREECOL_FOR_NH)
        if(P[i].Type == 5) {gm += P[i].Sink_Mass_Reservoir;}
#endif
#endif
        for(; f >= All.MaxPart && f < All.MaxPart + nn; f = Nodes[f].u.d.father)
        {
            size_t o = f - All.MaxPart;
            double *d = ds + MA_NSUM * o, *dmx = dm + MA_NMAX * o; long long *ii = is + MA_NI * o;
            double r0 = x[0] - Nodes[f].center[0], r1 = x[1] - Nodes[f].center[1], r2 = x[2] - Nodes[f].center[2];
            if(moments_audit_nearest_image(f)) {NEAREST_XYZ(r0, r1, r2, -1);}
            double r[3] = {r0, r1, r2};
            d[MA_M] += m; d[MA_GASM] += gm;
            for(k = 0; k < 3; k++) {d[MA_MX + k] += m * r[k]; d[MA_MV + k] += m * P[i].Vel[k] - P[i].dp[k];} /* a kick still pending in dp has not reached the nodes yet */
            if(is_sink) {d[MA_SINKM] += m; ii[MA_NSINK]++; for(k = 0; k < 3; k++) {d[MA_SMX + k] += m * r[k]; d[MA_SMV + k] += m * P[i].Vel[k] - P[i].dp[k];}}
            ii[MA_N]++; if(!(m > 0)) {ii[MA_NZERO]++;}
            dmx[MA_HMAX] = DMAX(dmx[MA_HMAX], hk); dmx[MA_VMAX] = DMAX(dmx[MA_VMAX], vb); dmx[MA_VABS] = DMAX(dmx[MA_VABS], vabs); dmx[MA_SOFT] = DMAX(dmx[MA_SOFT], soft); dmx[MA_SOFTP] = DMAX(dmx[MA_SOFTP], softp);
        }
    }

    /* top tree: owners' stored leaves, then every rank's sums */
    for(i = 0; i < NTopleaves; i++)
    {
        if(DomainTask[i] != ThisTask) {continue;}
        int no_l = DomainNodeIndex[i], o = no_l - All.MaxPart;
        if(o < 0 || o >= ntop) {continue;}
        ds[MA_NSUM * o + MA_OWN_M] = Nodes[no_l].u.d.mass; is[MA_NI * o + MA_OWN_N] = Nodes[no_l].N_part;
#ifdef SINK_CALC_DISTANCES
        ds[MA_NSUM * o + MA_OWN_SINKM] = Nodes[no_l].sink_mass;
#endif
#ifdef SINK_NODE_MOTION_TRACKED
        is[MA_NI * o + MA_OWN_NSINK] = Nodes[no_l].N_SINK;
#endif
    }
    if(ntop > 0)
    {
        MPI_Allreduce(MPI_IN_PLACE, ds, ntop * MA_NSUM, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, is, ntop * MA_NI, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, dm, ntop * MA_NMAX, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, deep, ntop, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, cmin, 3 * ntop, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, cmax, 3 * ntop, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        for(no = 0; no < ntop; no++) {for(k = 0; k < 3; k++) {if(cmin[3 * no + k] != cmax[3 * no + k]) {MOM_AUDIT_FAIL("top-level node %d centre[%d] differs across ranks (%.17g .. %.17g)", All.MaxPart + no, k, cmin[3 * no + k], cmax[3 * no + k]); break;}}}
    }

    /* compare */
    long long carried = 0, vmax_short = 0, soft_short = 0; double worst_com = 0, worst_widen = 0, worst_dv = 0, worst_vshort = 0, worst_sshort = 0;
    for(no = All.MaxPart; no < All.MaxPart + nn; no++)
    {
        size_t o = no - All.MaxPart;
        double *d = ds + MA_NSUM * o, *dmx = dm + MA_NMAX * o; long long *ii = is + MA_NI * o;
        int top = (o < (size_t) ntop), leaf = top ? leaf_of[o] : -1, fresh = deep[o];
        long long n = ii[MA_N], nz = ii[MA_NZERO], np_st = (long long) Nodes[no].N_part;
        double tolfac = 4.0 * (double) (n + NTask + 16) * eps;
        const char *where = top ? ((leaf >= 0) ? ((DomainTask[leaf] == ThisTask) ? "own top-level leaf" : "remote top-level leaf") : "internal top-level") : "local";
        if(np_st > n || np_st < n - nz) {MOM_AUDIT_FAIL("node %d (%s) N_part stored=%lld rederived=%lld (%lld zero-mass)", no, where, np_st, n, nz);}
        double m = d[MA_M], m0 = Nodes[no].u.d.mass;
        if(fabs(m0 - m) > tolfac * fabs(m)) {MOM_AUDIT_FAIL("node %d (%s, N=%lld) mass stored=%.17g rederived=%.17g (rel %.3g, tol %.3g)", no, where, n, m0, m, (m0 - m) / (fabs(m) + MIN_REAL_NUMBER), tolfac);}
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
        if(fabs(Nodes[no].gasmass - d[MA_GASM]) > tolfac * fabs(d[MA_GASM])) {MOM_AUDIT_FAIL("node %d (%s) gasmass stored=%.17g rederived=%.17g", no, where, (double) Nodes[no].gasmass, d[MA_GASM]);}
#endif
#ifdef SINK_CALC_DISTANCES
        if(fabs(Nodes[no].sink_mass - d[MA_SINKM]) > tolfac * fabs(d[MA_SINKM])) {MOM_AUDIT_FAIL("node %d (%s) sink_mass stored=%.17g rederived=%.17g", no, where, (double) Nodes[no].sink_mass, d[MA_SINKM]);}
#ifdef SINK_NODE_MOTION_TRACKED
        if(Nodes[no].N_SINK != ii[MA_NSINK]) {MOM_AUDIT_FAIL("node %d (%s) N_SINK stored=%d rederived=%lld", no, where, Nodes[no].N_SINK, ii[MA_NSINK]);}
#endif
#endif
        if(leaf >= 0 && DomainTask[leaf] != ThisTask) /* the exchange is a byte copy of the owner's node */
        {
            if(m0 != d[MA_OWN_M] || np_st != ii[MA_OWN_N]) {MOM_AUDIT_FAIL("node %d (remote leaf %d of task %d) copy mass=%.17g N_part=%lld, owner's mass=%.17g N_part=%lld", no, leaf, DomainTask[leaf], m0, np_st, d[MA_OWN_M], ii[MA_OWN_N]);}
#ifdef SINK_CALC_DISTANCES
            if(Nodes[no].sink_mass != d[MA_OWN_SINKM]) {MOM_AUDIT_FAIL("node %d (remote leaf %d) copy sink_mass=%.17g, owner's %.17g", no, leaf, (double) Nodes[no].sink_mass, d[MA_OWN_SINKM]);}
#endif
#ifdef SINK_NODE_MOTION_TRACKED
            if(Nodes[no].N_SINK != ii[MA_OWN_NSINK]) {MOM_AUDIT_FAIL("node %d (remote leaf %d) copy N_SINK=%d, owner's %lld", no, leaf, Nodes[no].N_SINK, ii[MA_OWN_NSINK]);}
#endif
        }
        if(top && leaf < 0) /* internal top-level: the combine of its 8 daughters, as force_treeupdate_pseudos forms it */
        {
            double msum = 0; long long nsum = 0; int nsink_sum = 0, p = Nodes[no].u.d.nextnode;
            for(k = 0; k < 8; k++)
            {
                if(p < All.MaxPart || p >= All.MaxPart + nn) {MOM_AUDIT_FAIL("internal top-level node %d daughter %d is %d", no, k, p); break;}
                msum += Nodes[p].u.d.mass; if(Nodes[p].u.d.mass > 0) {nsum += Nodes[p].N_part;}
#ifdef SINK_NODE_MOTION_TRACKED
                nsink_sum += Nodes[p].N_SINK;
#endif
                p = Nodes[p].u.d.sibling;
            }
            (void) nsink_sum;
            if(np_st != nsum || fabs(m0 - msum) > 16 * eps * fabs(msum)) {MOM_AUDIT_FAIL("internal top-level node %d: mass=%.17g N_part=%lld, daughters sum to mass=%.17g N_part=%lld", no, m0, np_st, msum, nsum);}
#ifdef SINK_NODE_MOTION_TRACKED
            if(Nodes[no].N_SINK != nsink_sum) {MOM_AUDIT_FAIL("internal top-level node %d: N_SINK=%d, daughters sum to %d", no, Nodes[no].N_SINK, nsink_sum);}
#endif
        }

        struct node_prediction pr; force_node_predict(no, All.Ti_Current, &pr);
        double scale = DMAX(fabs(Nodes[no].center[0]), DMAX(fabs(Nodes[no].center[1]), fabs(Nodes[no].center[2]))) + pr.len, vref = dmx[MA_VABS];
        double tol_x = tolfac * scale, tol_v = tolfac * vref;
        if(m > 0)
        {
            double off = 0, dv = 0;
            for(k = 0; k < 3; k++) {dv = DMAX(dv, fabs(pr.vs[k] - d[MA_MV + k] / m));}
            {double r0 = pr.s[0] - Nodes[no].center[0], r1 = pr.s[1] - Nodes[no].center[1], r2 = pr.s[2] - Nodes[no].center[2]; if(moments_audit_nearest_image(no)) {NEAREST_XYZ(r0, r1, r2, -1);}
            off = DMAX(fabs(r0 - d[MA_MX] / m), DMAX(fabs(r1 - d[MA_MX + 1] / m), fabs(r2 - d[MA_MX + 2] / m)));}
            if(fresh)
            {
                if(off > tol_x) {MOM_AUDIT_FAIL("node %d (%s, fresh, N=%lld) centre of mass off by %.3g (len %.3g, tol %.3g)", no, where, n, off, pr.len, tol_x);}
                if(dv > tol_v) {MOM_AUDIT_FAIL("node %d (%s, fresh, N=%lld) mass-weighted velocity off by %.3g (max member |v_k| %.3g, tol %.3g)", no, where, n, dv, vref, tol_v);}
            }
            else
            {
                double widen = pr.len - lo[o];
                carried++;
                worst_com = DMAX(worst_com, off / pr.len);
                if(widen > 0) {worst_widen = DMAX(worst_widen, off / widen);}
                if(vref > 0) {worst_dv = DMAX(worst_dv, dv / vref);}
                if(AuditBuildRootLen > 0 && off > widen + tol_x) {MOM_AUDIT_FAIL("node %d (%s, carried, N=%lld) centre of mass off by %.3g, beyond the %.3g its motion bound has widened len since the build (len %.3g, lag %lld ticks)", no, where, n, off, widen, pr.len, (long long) (All.Ti_Current - Nodes[no].Ti_current));}
                if(dv > 2 * DMAX(Extnodes[no].vmax, vref) + tol_v) {MOM_AUDIT_FAIL("node %d (%s, carried, N=%lld) mass-weighted velocity off by %.3g, beyond twice the motion bound %.3g", no, where, n, dv, DMAX(Extnodes[no].vmax, vref));}
            }
        }
        if(dmx[MA_HMAX] > 0 && pr.hmax < 0.999999 * dmx[MA_HMAX]) {MOM_AUDIT_FAIL("node %d (%s, %s) hmax %.10g below a member's predicted kernel %.10g", no, where, fresh ? "fresh" : "carried", pr.hmax, dmx[MA_HMAX]);}
        if(Extnodes[no].vmax < 0.999999 * dmx[MA_VMAX]) {vmax_short++; worst_vshort = DMAX(worst_vshort, dmx[MA_VMAX] / DMAX(Extnodes[no].vmax, MIN_REAL_NUMBER));}
        /* maxsoft decides where the gravity walk opens a node and softens the node's monopole, so falling short of
           a member's softening means a node used, or softened, as if its members were more compact than they are */
        if(pr.maxsoft < 0.999999 * dmx[MA_SOFT]) {MOM_AUDIT_FAIL("node %d (%s, %s, N=%lld) maxsoft %.10g below a member's softening %.10g", no, where, fresh ? "fresh" : "carried", n, pr.maxsoft, dmx[MA_SOFT]);}
        if(pr.maxsoft < 0.999999 * dmx[MA_SOFTP]) {soft_short++; worst_sshort = DMAX(worst_sshort, dmx[MA_SOFTP] / DMAX(pr.maxsoft, MIN_REAL_NUMBER));}
#ifdef SINK_CALC_DISTANCES
        if(d[MA_SINKM] > 0) /* sinks' ancestors are re-derived at every refresh on both paths */
        {
            double sm = d[MA_SINKM], off = 0, dv = 0;
            {double r0 = pr.sink_pos[0] - Nodes[no].center[0], r1 = pr.sink_pos[1] - Nodes[no].center[1], r2 = pr.sink_pos[2] - Nodes[no].center[2]; if(moments_audit_nearest_image(no)) {NEAREST_XYZ(r0, r1, r2, -1);}
            off = DMAX(fabs(r0 - d[MA_SMX] / sm), DMAX(fabs(r1 - d[MA_SMX + 1] / sm), fabs(r2 - d[MA_SMX + 2] / sm)));}
            if(off > tol_x) {MOM_AUDIT_FAIL("node %d (%s, %lld sinks) sink_pos off by %.3g (tol %.3g)", no, where, ii[MA_NSINK], off, tol_x);}
#ifdef SINK_NODE_MOTION_TRACKED
            for(k = 0; k < 3; k++) {dv = DMAX(dv, fabs(pr.sink_vel[k] - d[MA_SMV + k] / sm));}
            if(dv > tol_v) {MOM_AUDIT_FAIL("node %d (%s, %lld sinks) sink_vel off by %.3g (tol %.3g)", no, where, ii[MA_NSINK], dv, tol_v);}
#endif
        }
#endif
    }
    /* a remote copy of a top-level leaf, predicted to now, may not hold a smaller kernel bound than its owner's: the owner
       exchanges a raise only when its own copy falls short, so a copy behind it can miss a member's kernel (1e-9 allows
       the rounding of copies drifted in different steps) */
    if(ntop > 0)
    {
        std::vector<double> own(ntop, 0.0);
        for(int t = 0; t < ntop; t++) {int lf = leaf_of[t]; if(lf >= 0 && DomainTask[lf] == ThisTask) {struct node_prediction pq; force_node_predict(All.MaxPart + t, All.Ti_Current, &pq); own[t] = pq.hmax;}}
        MPI_Allreduce(MPI_IN_PLACE, own.data(), ntop, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        for(int t = 0; t < ntop; t++)
        {
            int lf = leaf_of[t]; if(lf < 0 || DomainTask[lf] == ThisTask) {continue;}
            struct node_prediction pq; force_node_predict(All.MaxPart + t, All.Ti_Current, &pq);
            if(pq.hmax < own[t] * (1 - 1e-9)) {MOM_AUDIT_FAIL("node %d (remote leaf %d of task %d) hmax %.10g below the owner's %.10g (ratio %.9f)", All.MaxPart + t, lf, DomainTask[lf], pq.hmax, own[t], pq.hmax / own[t]);}
        }
    }
#undef MOM_AUDIT_FAIL
    TreeMomAuditCount++; TreeMomAuditCarried += carried; TreeMomAuditVmaxShort += vmax_short; TreeMomAuditSoftShort += soft_short;
    TreeMomAuditWorstCOM = DMAX(TreeMomAuditWorstCOM, worst_com); TreeMomAuditWorstCOMWiden = DMAX(TreeMomAuditWorstCOMWiden, worst_widen); TreeMomAuditWorstDV = DMAX(TreeMomAuditWorstDV, worst_dv);
    TreeMomAuditWorstVmaxShort = DMAX(TreeMomAuditWorstVmaxShort, worst_vshort); TreeMomAuditWorstSoftShort = DMAX(TreeMomAuditWorstSoftShort, worst_sshort);
    myfree(cmin); myfree(deep); myfree(leaf_of); myfree(lo); myfree(dm); myfree(is); myfree(ds);
    if(nbad) {printf("TREE-MOMENTS-AUDIT task %d [%s]: %d failed node checks (%s refresh state)\n", ThisTask, tag, nbad, AuditFreshAll ? "fully derived" : "incremental"); fflush(stdout); endrun(91575);}
}


/*! Tier-2 geometric audit (TREE_INTEGRITY_AUDITS builds only). The moments audit checks the moments
 *  against their members; this one checks the geometry the walks rely on, with every local particle
 *  and node predicted to All.Ti_Current (an incremental refresh leaves untouched nodes lagging):
 *  (a) each particle lies inside every ancestor's box, center +- len/2 -- the neighbour search
 *      discards a node by exactly that box (rkern + len/2), so a member outside it can be missed.
 *      REPORTED, not fatal: force_drift_node grows the half-width at exactly the speed of the
 *      node's fastest member, so a member that is both the fastest and sitting on the face has zero
 *      margin by construction, and any historical one-kick shortfall (~1e-10 in code units here)
 *      persists forever since len never shrinks. That floor is not a diagnosable defect class --
 *      it moves or vanishes with a recompile -- whereas the systematic classes this audit did catch
 *      showed up on many particles at once and grew with time, which the count and worst case
 *      printed here still expose. Totals go to cpu.txt per global step;
 *  (b) each gas particle's kernel is covered by its parent's hmax (searches both ways read hmax).
 *  (b) is exact, with no such floor, and fatal. (Centres of mass are force_tree_moments_audit's.)
 *  Run right after a build or a moments refresh. Rank-local (no collectives). */
long long TreeGeoAuditCount = 0;      /*!< rank-local: geometry audits run */
long long TreeGeoAuditBoxCount = 0;   /*!< ... of which found a box-containment excess */
double TreeGeoAuditWorstLen = 0;      /*!< worst box excess seen, in units of the node length */
double TreeGeoAuditWorstH = 0;        /*!< ... and of the offending particle's kernel/softening */
void force_tree_geometry_audit(const char *tag)
{
    if(Numnodestree <= 0) {return;}
    double xtmp, ytmp, ztmp; (void) xtmp; (void) ytmp; (void) ztmp; /* scratch for the periodic macros */
    double *plen = (double *) mymalloc("geo_audit_len", (size_t) Numnodestree * 2 * sizeof(double)), *phmax = plen + Numnodestree; /* per node: predicted len, hmax */
    long long nbad[2] = {0, 0};
    double worst[3] = {0, 0, 0}; /* box excess in len, box excess in h, kernel/hmax */
    int i, k, no, worst_i = -1, worst_f = -1;
    for(no = All.MaxPart; no < All.MaxPart + Numnodestree; no++) {struct node_prediction pr; force_node_predict(no, All.Ti_Current, &pr); plen[no - All.MaxPart] = pr.len; phmax[no - All.MaxPart] = pr.hmax;}
    for(i = 0; i < NumPart; i++)
    {
        int f = Father[i];
        if(P[i].Mass <= 0 || f < All.MaxPart || f >= All.MaxPart + Numnodestree) {continue;}
        Vec3<MyDouble> x; double h = force_predict_to_current(i, x);
        if(P[i].Type == 0)
        {
            double hneed = DMIN(h, All.MaxKernelRadius), hm = phmax[f - All.MaxPart];
            if(hm < 0.999999 * hneed) {nbad[1]++; worst[2] = DMAX(worst[2], hneed / DMAX(hm, MIN_REAL_NUMBER));}
        }
        double hscale = (P[i].Type == 0) ? h : ForceSoftening_KernelRadius(i);
        for(; f >= All.MaxPart && f < All.MaxPart + Numnodestree; f = Nodes[f].u.d.father)
        {
            double dx = x[0] - Nodes[f].center[0], dy = x[1] - Nodes[f].center[1], dz = x[2] - Nodes[f].center[2], len = plen[f - All.MaxPart];
            double d = DMAX(NGB_PERIODIC_BOX_LONG_X(dx,dy,dz,-1), DMAX(NGB_PERIODIC_BOX_LONG_Y(dx,dy,dz,-1), NGB_PERIODIC_BOX_LONG_Z(dx,dy,dz,-1)));
            double excess = d - 0.5 * len;
            if(excess > 0) {nbad[0]++; if(excess / len > worst[0]) {worst[0] = excess / len; worst_i = i; worst_f = f;} if(hscale > 0) {worst[1] = DMAX(worst[1], excess / hscale);}}
        }
    }
    myfree(plen);
    TreeGeoAuditCount++;
    if(nbad[0]) {TreeGeoAuditBoxCount++; TreeGeoAuditWorstLen = DMAX(TreeGeoAuditWorstLen, worst[0]); TreeGeoAuditWorstH = DMAX(TreeGeoAuditWorstH, worst[1]);}
    if(nbad[0] || nbad[1])
    {
        printf("TREE-GEOMETRY-AUDIT task %d [%s] t=%.10g: %lld particle-ancestor pairs outside the node box (worst %.3g len, %.3g h); %lld gas kernels above parent hmax (worst x%.4g)\n",
               ThisTask, tag, All.Time, nbad[0], worst[0], worst[1], nbad[1], worst[2]);
        if(worst_i >= 0)
        {
            double vm = 0; for(k = 0; k < 3; k++) {vm = DMAX(vm, fabs(P[worst_i].Vel[k]));}
            printf("TREE-GEOMETRY-AUDIT task %d: worst box excess: particle %d ID=%llu Type=%d TimeBin=%d lagging %lld ticks, max|v_k|=%g; node %d (N_part=%d, top-level=%d, lagging %lld ticks) vmax=%g len=%g\n",
                   ThisTask, worst_i, (unsigned long long) P[worst_i].ID, P[worst_i].Type, P[worst_i].TimeBin, (long long) (All.Ti_Current - P[worst_i].Ti_current), vm,
                   worst_f, Nodes[worst_f].N_part, (Nodes[worst_f].u.d.bitflags & ((1 << BITFLAG_TOPLEVEL) | (1 << BITFLAG_INTERNAL_TOPLEVEL))) ? 1 : 0,
                   (long long) (All.Ti_Current - Nodes[worst_f].Ti_current), Extnodes[worst_f].vmax, Nodes[worst_f].len);
        }
        fflush(stdout);
        if(nbad[1]) {endrun(91573);} /* the exact check is fatal; the box excess is reported */
    }
}


/*! Tier-2 walk-time audit (TREE_INTEGRITY_AUDITS builds only). The geometry audit runs where the
 *  bounds have just been re-derived from the members, so it cannot see how they evolve under lazy
 *  drift. This one runs after the step's force walks, when the nodes they opened and the members they
 *  drifted are current, and checks every (current member, current ancestor) pair exactly, with no
 *  prediction: (a) the member lies inside the node's box, center +- len/2, which the drift widens by
 *  the members' motion bound -- REPORTED and counted with the geometry audit's box totals, as there;
 *  (b) a gas member's kernel is within the node's hmax, which a symmetric search discards a node by --
 *  fatal. Lagging nodes and members are skipped. Rank-local. */
void force_tree_walk_audit(const char *tag)
{
    if(Numnodestree <= 0) {return;}
    double xtmp, ytmp, ztmp; (void) xtmp; (void) ytmp; (void) ztmp; /* scratch for the periodic macros */
    long long nbox = 0, nh = 0; double worst_box = 0, worst_box_h = 0, worst_h = 0; int box_i = -1, box_f = -1, h_i = -1, h_f = -1;
    for(int i = 0; i < NumPart; i++)
    {
        if(P[i].Mass <= 0 || P[i].Ti_current != All.Ti_Current) {continue;}
        double hneed = (P[i].Type == 0) ? DMIN(P[i].KernelRadius, All.MaxKernelRadius) : 0;
        double hscale = (P[i].Type == 0) ? P[i].KernelRadius : ForceSoftening_KernelRadius(i);
        for(int f = Father[i]; f >= All.MaxPart && f < All.MaxPart + Numnodestree; f = Nodes[f].u.d.father)
        {
            if(Nodes[f].Ti_current != All.Ti_Current) {continue;}
            double dx = P[i].Pos[0] - Nodes[f].center[0], dy = P[i].Pos[1] - Nodes[f].center[1], dz = P[i].Pos[2] - Nodes[f].center[2];
            double excess = DMAX(NGB_PERIODIC_BOX_LONG_X(dx,dy,dz,-1), DMAX(NGB_PERIODIC_BOX_LONG_Y(dx,dy,dz,-1), NGB_PERIODIC_BOX_LONG_Z(dx,dy,dz,-1))) - 0.5 * Nodes[f].len;
            if(excess > 0) {nbox++; if(excess / Nodes[f].len > worst_box) {worst_box = excess / Nodes[f].len; box_i = i; box_f = f;} if(hscale > 0) {worst_box_h = DMAX(worst_box_h, excess / hscale);}}
            if(hneed > 0 && Extnodes[f].hmax < 0.999999 * hneed)
            {
                nh++; double r = hneed / DMAX(Extnodes[f].hmax, MIN_REAL_NUMBER);
                if(r > worst_h) {worst_h = r; h_i = i; h_f = f;}
            }
        }
    }
    TreeGeoAuditCount++;
    if(nbox)
    {
        TreeGeoAuditBoxCount++; TreeGeoAuditWorstLen = DMAX(TreeGeoAuditWorstLen, worst_box); TreeGeoAuditWorstH = DMAX(TreeGeoAuditWorstH, worst_box_h);
        printf("TREE-WALK-AUDIT task %d [%s] t=%.10g: %lld (current member, current ancestor) pairs outside the node box (worst %.3g len, %.3g h): particle %d ID=%llu Type=%d TimeBin=%d; node %d N_part=%d vmax=%g len=%g\n",
               ThisTask, tag, All.Time, nbox, worst_box, worst_box_h, box_i, (unsigned long long) P[box_i].ID, P[box_i].Type, P[box_i].TimeBin, box_f, Nodes[box_f].N_part, Extnodes[box_f].vmax, Nodes[box_f].len);
        fflush(stdout);
    }
    if(nh)
    {
        printf("TREE-WALK-AUDIT task %d [%s] t=%.10g: %lld (gas member, current ancestor) pairs with the kernel above the node hmax; worst x%.6g: particle %d ID=%llu TimeBin=%d DivVel=%g h=%g, node %d hmax=%g divVmax=%g N_part=%d\n",
               ThisTask, tag, All.Time, nh, worst_h, h_i, (unsigned long long) P[h_i].ID, P[h_i].TimeBin, P[h_i].Particle_DivVel, P[h_i].KernelRadius,
               h_f, Extnodes[h_f].hmax, Extnodes[h_f].divVmax, Nodes[h_f].N_part);
        fflush(stdout);
        endrun(91574); /* the exact check is fatal; the box excess is reported */
    }
}
#endif
