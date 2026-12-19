#ifndef SUBCLUSTER_IO_H
#define SUBCLUSTER_IO_H
/* subcluster_tab_NNN.hdf5: the SUBCLUSTER catalogue of one output, separate from the halo catalogue
   (fof_subhalo_tab_NNN.hdf5), which its host references point into. Serial HDF5 (plain C API, versioned calls), host
   code, no GIZMO globals. Conventions as GADGET-4's subhalo fields: lengths comoving code units, velocities physical
   peculiar, masses code units. Keys are (ID, child number) pairs.
   /Header      Time, Redshift, BoxSize, Nclusters_Total, Nmembers_Total, Nmultiples_Total, Nhosts_Searched,
                Nhosts_Skipped, Ncandidates, Ndissolved, Ninvalid, Nprevious_Clusters, Nrecovered, PreviousCatalogue
   /Parameters  one attribute per parameter (subcluster_param_list)
   /Cluster     ClusterLen, ClusterOffset, ClusterMass, ClusterPos, ClusterVel, ClusterHalfmassRad, ClusterVelDisp,
                ClusterJacobiRad (0: undefined), ClusterHostDistance, ClusterGasMass, ClusterAge{Mean,Std,Min,Max},
                ClusterMetallicity{Mean,Std,Min,Max}, ClusterNmultiples, ClusterMostBoundKey, ClusterHostSubhaloNr
                (the subhalo with the largest share of the member mass; -1: the largest share is bound to no subhalo), ClusterHostGroupNr, ClusterHostMostBoundKey,
                ClusterPrevNr (main progenitor in the previous catalogue = ProgClusterNr of the link file; -1: none), ClusterTracked
   /IDs         ParticleIDs, ParticleChildIDsNumber: members, cluster after cluster, most bound first
   /Multiples   MultipleCluster, MultipleMemberA, MultipleMemberB (index into /IDs, or -(row + 1)),
                MultipleSemiMajorAxis, MultipleEccentricity, MultipleEnergy */
#include <hdf5.h>
#include <math.h>
#include <string>
#include <vector>
#include <utility>
#include "subcluster_track.h"

typedef long long sc_int;
typedef unsigned long long sc_uint;

struct subcluster_file
{
    double time = 0, redshift = 0, boxsize = 0;
    sc_int nhost_searched = 0, nhost_skipped = 0, ncandidate = 0, ndissolved = 0, ninvalid = 0, nprevious = 0, nrecovered = 0;
    std::string previous;
    std::vector<std::pair<std::string, double> > params;
    std::vector<sc_int> len, offset, nmult, host_sub, host_group, prev_nr, tracked;
    std::vector<double> mass, pos, vel, rhalf, sigma, rjacobi, hostdist, gasmass, age_mean, age_std, age_min, age_max, met_mean, met_std, met_min, met_max;
    std::vector<sc_uint> mostbound, host_mostbound;   /* 2 per cluster: ID, child */
    std::vector<sc_uint> id, child;
    std::vector<sc_int> mcl, ma, mb;
    std::vector<double> msma, mecc, me;
    /* analysis columns, written and not read back: /Cluster datasets (rows = clusters), /Hosts datasets (rows = searched FOF groups or hosts),
       extra /Header numbers and texts (units, definitions) */
    struct column {std::string name; int ncol; std::vector<double> v;};
    std::vector<column> extra, hosts;
    std::vector<std::pair<std::string, double> > header_extra; std::vector<std::pair<std::string, std::string> > notes;
    std::vector<double> &col(const char *name, int ncol) {for(auto &c : extra) {if(c.name == name) {return c.v;}} extra.push_back(column{name, ncol, {}}); return extra.back().v;}
    std::vector<double> &hostcol(const char *name, int ncol) {for(auto &c : hosts) {if(c.name == name) {return c.v;}} hosts.push_back(column{name, ncol, {}}); return hosts.back().v;}
};

/* names and values of all parameters, in file order */
static inline std::vector<std::pair<std::string, double> > subcluster_param_list(const subcluster_params &sp, const hbt_unbind_params &up, const hbt_tree_params &tp, const hbt_history_params &hp)
{
    std::vector<std::pair<std::string, double> > v;
    auto add = [&v](const char *name, double x) {v.push_back(std::make_pair(std::string(name), x));};
    add("LinkLengthPhysical", sp.link_length); add("MinStars", (double)sp.min_stars); add("FindMultiples", sp.find_multiples); add("MultipleIsolation", sp.multiple_isolation);
    add("GasInBindingEnergy", sp.gas_in_binding_energy); add("GasAttachLengthPhysical", sp.gas_attach_length); add("StarSofteningPhysical", sp.star_softening);
    add("StarSofteningOverride", sp.star_softening_override); add("KernelRadiusPerSoftening", sp.kernel_radius_per_softening); add("JacobiFactor", sp.jacobi_factor);
    add("UnbindMinRemovedPerPass", (double)sp.unbind_min_removed); add("MinHostStars", (double)sp.min_host_stars); add("MinHostStellarMass", sp.min_host_stellar_mass);
    add("TrackPrevious", sp.track_previous);
    add("GravityConstant", up.G); add("UnbindFracFrameUpdate", up.frac_frame_update); add("UnbindFracPotentialUpdate", up.frac_potential_update); add("UnbindMaxIter", up.max_iter);
    add("TreeTheta", tp.theta); add("TreeLeafSize", tp.leaf_size); add("TreeDirectBelow", (double)tp.direct_below);
    add("TrackNumMostBound", hp.ntrack); add("TrackWeightExponent", hp.exponent); add("TrackLineage", 0); add("TrackShareWeight", hp.share_weight);
    add("SearchPerHost", sp.search_per_host); add("KetjuChainPairsUnsoftened", sp.chains_unsoftened);   /* new entries at the end: the order of the earlier ones is kept */
    return v;
}

static inline int sc_wr(hid_t g, const char *name, hid_t type, const void *data, hsize_t n, hsize_t ncol)
{
    hsize_t dims[2] = {n, ncol};
    const hid_t space = H5Screate_simple(ncol > 1 ? 2 : 1, dims, NULL), ds = H5Dcreate2(g, name, type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    int bad = (space < 0 || ds < 0);
    if(!bad && n > 0) {bad = (H5Dwrite(ds, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data) < 0);}
    if(ds >= 0) {H5Dclose(ds);} if(space >= 0) {H5Sclose(space);}
    return bad;
}
static inline int sc_wr_attr(hid_t g, const char *name, hid_t type, const void *v)
{
    const hid_t space = H5Screate(H5S_SCALAR), at = H5Acreate2(g, name, type, space, H5P_DEFAULT, H5P_DEFAULT);
    const int bad = (at < 0) || (H5Awrite(at, type, v) < 0);
    if(at >= 0) {H5Aclose(at);} H5Sclose(space);
    return bad;
}
static inline int sc_rd_attr(hid_t g, const char *name, hid_t type, void *v)
{
    const hid_t at = H5Aopen(g, name, H5P_DEFAULT);
    const int bad = (at < 0) || (H5Aread(at, type, v) < 0);
    if(at >= 0) {H5Aclose(at);}
    return bad;
}
template <typename T>
static inline int sc_rd(hid_t g, const char *name, hid_t type, std::vector<T> &out, hsize_t ncol)
{
    const hid_t ds = H5Dopen2(g, name, H5P_DEFAULT);
    if(ds < 0) {return 1;}
    const hid_t space = H5Dget_space(ds); hsize_t dims[2] = {0, 1};
    const int rank = H5Sget_simple_extent_dims(space, dims, NULL);
    int bad = (rank != (ncol > 1 ? 2 : 1)) || (ncol > 1 && dims[1] != ncol);
    if(!bad) {out.resize(dims[0] * ncol); if(dims[0] > 0) {bad = (H5Dread(ds, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data()) < 0);}}
    H5Sclose(space); H5Dclose(ds);
    return bad;
}

/* the datasets of /Cluster with one double per cluster, in file order */
static inline std::vector<std::pair<const char *, std::vector<double> subcluster_file::*> > subcluster_cluster_doubles(void)
{
    typedef std::pair<const char *, std::vector<double> subcluster_file::*> e;
    return {e("ClusterMass", &subcluster_file::mass), e("ClusterHalfmassRad", &subcluster_file::rhalf), e("ClusterVelDisp", &subcluster_file::sigma),
            e("ClusterJacobiRad", &subcluster_file::rjacobi), e("ClusterHostDistance", &subcluster_file::hostdist), e("ClusterGasMass", &subcluster_file::gasmass),
            e("ClusterAgeMean", &subcluster_file::age_mean), e("ClusterAgeStd", &subcluster_file::age_std), e("ClusterAgeMin", &subcluster_file::age_min), e("ClusterAgeMax", &subcluster_file::age_max),
            e("ClusterMetallicityMean", &subcluster_file::met_mean), e("ClusterMetallicityStd", &subcluster_file::met_std), e("ClusterMetallicityMin", &subcluster_file::met_min),
            e("ClusterMetallicityMax", &subcluster_file::met_max)};
}
static inline std::vector<std::pair<const char *, std::vector<sc_int> subcluster_file::*> > subcluster_cluster_ints(void)
{
    typedef std::pair<const char *, std::vector<sc_int> subcluster_file::*> e;
    return {e("ClusterLen", &subcluster_file::len), e("ClusterOffset", &subcluster_file::offset), e("ClusterNmultiples", &subcluster_file::nmult), e("ClusterHostSubhaloNr", &subcluster_file::host_sub),
            e("ClusterHostGroupNr", &subcluster_file::host_group), e("ClusterPrevNr", &subcluster_file::prev_nr), e("ClusterTracked", &subcluster_file::tracked)};
}

/* 0 if f is consistent (all per-cluster arrays of one length, offsets and lengths match /IDs), else the number of problems */
static inline int subcluster_file_check(const subcluster_file &f)
{
    const size_t nc = f.len.size(); int bad = 0;
    for(const auto &e : subcluster_cluster_doubles()) {if((f.*(e.second)).size() != nc) {bad++;}}
    for(const auto &e : subcluster_cluster_ints()) {if((f.*(e.second)).size() != nc) {bad++;}}
    if(f.pos.size() != 3 * nc || f.vel.size() != 3 * nc || f.mostbound.size() != 2 * nc || f.host_mostbound.size() != 2 * nc) {bad++;}
    if(f.id.size() != f.child.size()) {bad++;}
    sc_int run = 0;
    for(size_t c = 0; c < nc && bad == 0; c++) {if(f.offset[c] != run || f.len[c] < 0) {bad++;} run += f.len[c];}
    if(bad == 0 && run != (sc_int)f.id.size()) {bad++;}
    const size_t nm = f.mcl.size();
    if(f.ma.size() != nm || f.mb.size() != nm || f.msma.size() != nm || f.mecc.size() != nm || f.me.size() != nm) {bad++;}
    return bad;
}

/* writes the catalogue; returns 0, or nonzero if f is inconsistent or a call failed */
static inline int subcluster_write(const char *fname, const subcluster_file &f)
{
    if(subcluster_file_check(f) != 0) {return 2;}
    const hid_t file = H5Fcreate(fname, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if(file < 0) {return 1;}
    int bad = 0; const hsize_t nc = f.len.size();
    hid_t g = H5Gcreate2(file, "/Header", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    const sc_int ncl = (sc_int)nc, nmem = (sc_int)f.id.size(), nmul = (sc_int)f.mcl.size();
    bad += sc_wr_attr(g, "Time", H5T_NATIVE_DOUBLE, &f.time) + sc_wr_attr(g, "Redshift", H5T_NATIVE_DOUBLE, &f.redshift) + sc_wr_attr(g, "BoxSize", H5T_NATIVE_DOUBLE, &f.boxsize);
    bad += sc_wr_attr(g, "Nclusters_Total", H5T_NATIVE_LLONG, &ncl) + sc_wr_attr(g, "Nmembers_Total", H5T_NATIVE_LLONG, &nmem) + sc_wr_attr(g, "Nmultiples_Total", H5T_NATIVE_LLONG, &nmul);
    bad += sc_wr_attr(g, "Nhosts_Searched", H5T_NATIVE_LLONG, &f.nhost_searched) + sc_wr_attr(g, "Nhosts_Skipped", H5T_NATIVE_LLONG, &f.nhost_skipped);
    bad += sc_wr_attr(g, "Ncandidates", H5T_NATIVE_LLONG, &f.ncandidate) + sc_wr_attr(g, "Ndissolved", H5T_NATIVE_LLONG, &f.ndissolved) + sc_wr_attr(g, "Ninvalid", H5T_NATIVE_LLONG, &f.ninvalid);
    bad += sc_wr_attr(g, "Nprevious_Clusters", H5T_NATIVE_LLONG, &f.nprevious) + sc_wr_attr(g, "Nrecovered", H5T_NATIVE_LLONG, &f.nrecovered);
    {
        const hid_t st = H5Tcopy(H5T_C_S1); H5Tset_size(st, f.previous.size() + 1);
        bad += sc_wr_attr(g, "PreviousCatalogue", st, f.previous.c_str()); H5Tclose(st);
    }
    for(const auto &p : f.header_extra) {bad += sc_wr_attr(g, p.first.c_str(), H5T_NATIVE_DOUBLE, &p.second);}
    for(const auto &p : f.notes) {const hid_t st = H5Tcopy(H5T_C_S1); H5Tset_size(st, p.second.size() + 1); bad += sc_wr_attr(g, p.first.c_str(), st, p.second.c_str()); H5Tclose(st);}
    H5Gclose(g);
    g = H5Gcreate2(file, "/Parameters", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    for(const auto &p : f.params) {bad += sc_wr_attr(g, p.first.c_str(), H5T_NATIVE_DOUBLE, &p.second);}
    H5Gclose(g);
    g = H5Gcreate2(file, "/Cluster", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    for(const auto &e : subcluster_cluster_ints()) {bad += sc_wr(g, e.first, H5T_NATIVE_LLONG, (f.*(e.second)).data(), nc, 1);}
    for(const auto &e : subcluster_cluster_doubles()) {bad += sc_wr(g, e.first, H5T_NATIVE_DOUBLE, (f.*(e.second)).data(), nc, 1);}
    bad += sc_wr(g, "ClusterPos", H5T_NATIVE_DOUBLE, f.pos.data(), nc, 3) + sc_wr(g, "ClusterVel", H5T_NATIVE_DOUBLE, f.vel.data(), nc, 3);
    bad += sc_wr(g, "ClusterMostBoundKey", H5T_NATIVE_ULLONG, f.mostbound.data(), nc, 2) + sc_wr(g, "ClusterHostMostBoundKey", H5T_NATIVE_ULLONG, f.host_mostbound.data(), nc, 2);
    for(const auto &c : f.extra) {if(c.v.size() != (size_t)nc * c.ncol) {bad++;} else {bad += sc_wr(g, c.name.c_str(), H5T_NATIVE_DOUBLE, c.v.data(), nc, c.ncol);}}
    H5Gclose(g);
    if(!f.hosts.empty())
    {
        g = H5Gcreate2(file, "/Hosts", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        for(const auto &c : f.hosts) {bad += sc_wr(g, c.name.c_str(), H5T_NATIVE_DOUBLE, c.v.data(), c.v.size() / c.ncol, c.ncol);}
        H5Gclose(g);
    }
    g = H5Gcreate2(file, "/IDs", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    bad += sc_wr(g, "ParticleIDs", H5T_NATIVE_ULLONG, f.id.data(), f.id.size(), 1) + sc_wr(g, "ParticleChildIDsNumber", H5T_NATIVE_ULLONG, f.child.data(), f.child.size(), 1);
    H5Gclose(g);
    g = H5Gcreate2(file, "/Multiples", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    const hsize_t nm = f.mcl.size();
    bad += sc_wr(g, "MultipleCluster", H5T_NATIVE_LLONG, f.mcl.data(), nm, 1) + sc_wr(g, "MultipleMemberA", H5T_NATIVE_LLONG, f.ma.data(), nm, 1) + sc_wr(g, "MultipleMemberB", H5T_NATIVE_LLONG, f.mb.data(), nm, 1);
    bad += sc_wr(g, "MultipleSemiMajorAxis", H5T_NATIVE_DOUBLE, f.msma.data(), nm, 1) + sc_wr(g, "MultipleEccentricity", H5T_NATIVE_DOUBLE, f.mecc.data(), nm, 1) + sc_wr(g, "MultipleEnergy", H5T_NATIVE_DOUBLE, f.me.data(), nm, 1);
    H5Gclose(g);
    if(H5Fclose(file) < 0) {bad++;}
    return bad;
}

/* reads a catalogue; the parameter names are those of subcluster_param_list (one missing in the file reads as NAN); returns 0 or nonzero on failure */
static inline int subcluster_read(const char *fname, subcluster_file &f)
{
    const hid_t file = H5Fopen(fname, H5F_ACC_RDONLY, H5P_DEFAULT);
    if(file < 0) {return 1;}
    int bad = 0; f = subcluster_file();
    hid_t g = H5Gopen2(file, "/Header", H5P_DEFAULT);
    sc_int ncl = 0, nmem = 0, nmul = 0;
    bad += sc_rd_attr(g, "Time", H5T_NATIVE_DOUBLE, &f.time) + sc_rd_attr(g, "Redshift", H5T_NATIVE_DOUBLE, &f.redshift) + sc_rd_attr(g, "BoxSize", H5T_NATIVE_DOUBLE, &f.boxsize);
    bad += sc_rd_attr(g, "Nclusters_Total", H5T_NATIVE_LLONG, &ncl) + sc_rd_attr(g, "Nmembers_Total", H5T_NATIVE_LLONG, &nmem) + sc_rd_attr(g, "Nmultiples_Total", H5T_NATIVE_LLONG, &nmul);
    bad += sc_rd_attr(g, "Nhosts_Searched", H5T_NATIVE_LLONG, &f.nhost_searched) + sc_rd_attr(g, "Nhosts_Skipped", H5T_NATIVE_LLONG, &f.nhost_skipped);
    bad += sc_rd_attr(g, "Ncandidates", H5T_NATIVE_LLONG, &f.ncandidate) + sc_rd_attr(g, "Ndissolved", H5T_NATIVE_LLONG, &f.ndissolved) + sc_rd_attr(g, "Ninvalid", H5T_NATIVE_LLONG, &f.ninvalid);
    bad += sc_rd_attr(g, "Nprevious_Clusters", H5T_NATIVE_LLONG, &f.nprevious) + sc_rd_attr(g, "Nrecovered", H5T_NATIVE_LLONG, &f.nrecovered);
    {
        const hid_t at = H5Aopen(g, "PreviousCatalogue", H5P_DEFAULT);
        if(at < 0) {bad++;}
        else
        {
            const hid_t st = H5Aget_type(at); std::vector<char> buf(H5Tget_size(st) + 1, 0);
            if(H5Aread(at, st, buf.data()) < 0) {bad++;}
            f.previous = std::string(buf.data()); H5Tclose(st); H5Aclose(at);
        }
    }
    H5Gclose(g);
    g = H5Gopen2(file, "/Parameters", H5P_DEFAULT);
    f.params = subcluster_param_list(subcluster_params_default(1.), hbt_unbind_params_default(), hbt_tree_params_default(), hbt_history_params_default());
    for(auto &p : f.params) {if(H5Aexists(g, p.first.c_str()) > 0) {bad += sc_rd_attr(g, p.first.c_str(), H5T_NATIVE_DOUBLE, &p.second);} else {p.second = NAN;}}   /* a parameter the writing version did not have: not a number */
    H5Gclose(g);
    g = H5Gopen2(file, "/Cluster", H5P_DEFAULT);
    for(const auto &e : subcluster_cluster_ints()) {bad += sc_rd(g, e.first, H5T_NATIVE_LLONG, f.*(e.second), 1);}
    for(const auto &e : subcluster_cluster_doubles()) {bad += sc_rd(g, e.first, H5T_NATIVE_DOUBLE, f.*(e.second), 1);}
    bad += sc_rd(g, "ClusterPos", H5T_NATIVE_DOUBLE, f.pos, 3) + sc_rd(g, "ClusterVel", H5T_NATIVE_DOUBLE, f.vel, 3);
    bad += sc_rd(g, "ClusterMostBoundKey", H5T_NATIVE_ULLONG, f.mostbound, 2) + sc_rd(g, "ClusterHostMostBoundKey", H5T_NATIVE_ULLONG, f.host_mostbound, 2);
    H5Gclose(g);
    g = H5Gopen2(file, "/IDs", H5P_DEFAULT);
    bad += sc_rd(g, "ParticleIDs", H5T_NATIVE_ULLONG, f.id, 1) + sc_rd(g, "ParticleChildIDsNumber", H5T_NATIVE_ULLONG, f.child, 1);
    H5Gclose(g);
    g = H5Gopen2(file, "/Multiples", H5P_DEFAULT);
    bad += sc_rd(g, "MultipleCluster", H5T_NATIVE_LLONG, f.mcl, 1) + sc_rd(g, "MultipleMemberA", H5T_NATIVE_LLONG, f.ma, 1) + sc_rd(g, "MultipleMemberB", H5T_NATIVE_LLONG, f.mb, 1);
    bad += sc_rd(g, "MultipleSemiMajorAxis", H5T_NATIVE_DOUBLE, f.msma, 1) + sc_rd(g, "MultipleEccentricity", H5T_NATIVE_DOUBLE, f.mecc, 1) + sc_rd(g, "MultipleEnergy", H5T_NATIVE_DOUBLE, f.me, 1);
    H5Gclose(g);
    H5Fclose(file);
    if((sc_int)f.len.size() != ncl || (sc_int)f.id.size() != nmem || (sc_int)f.mcl.size() != nmul) {bad++;}
    return bad + subcluster_file_check(f);
}

/* number of fields in which two catalogues differ (0: identical) */
static inline int subcluster_file_differences(const subcluster_file &a, const subcluster_file &b)
{
    int nd = 0;
    nd += (a.time != b.time) + (a.redshift != b.redshift) + (a.boxsize != b.boxsize) + (a.nhost_searched != b.nhost_searched) + (a.nhost_skipped != b.nhost_skipped) + (a.ncandidate != b.ncandidate);
    nd += (a.ndissolved != b.ndissolved) + (a.ninvalid != b.ninvalid) + (a.nprevious != b.nprevious) + (a.nrecovered != b.nrecovered) + (a.previous != b.previous) + (a.params != b.params);
    for(const auto &e : subcluster_cluster_doubles()) {nd += (a.*(e.second) != b.*(e.second));}
    for(const auto &e : subcluster_cluster_ints()) {nd += (a.*(e.second) != b.*(e.second));}
    nd += (a.pos != b.pos) + (a.vel != b.vel) + (a.mostbound != b.mostbound) + (a.host_mostbound != b.host_mostbound) + (a.id != b.id) + (a.child != b.child);
    nd += (a.mcl != b.mcl) + (a.ma != b.ma) + (a.mb != b.mb) + (a.msma != b.msma) + (a.mecc != b.mecc) + (a.me != b.me);
    return nd;
}

/* Link files of two cluster catalogues (names as the subhalo link files): desc file next to the previous catalogue
   (/Cluster: ClusterNr, DescClusterNr, FirstDescClusterNr, NextProgClusterNr, DescByFallback, Dissolved), prog file next to
   the current one (/Cluster: ClusterNr, ProgClusterNr, FirstProgClusterNr, NextDescClusterNr, ProgByFallback). -1: none.
   Returns 0, or nonzero on failure. */
static inline int subcluster_write_links(const char *desc_name, const char *prog_name, const subcluster_links &L, long long nprev, long long ncurr, long long prevnum, long long num)
{
    int bad = 0;
    for(int which = 0; which < 2; which++)
    {
        const hid_t f = H5Fcreate(which ? prog_name : desc_name, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
        if(f < 0) {return 1;}
        const long long n = which ? ncurr : nprev, other = which ? prevnum : num; long long one = 1;
        hid_t g = H5Gcreate2(f, "/Header", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        bad += sc_wr_attr(g, "Nclusters_ThisFile", H5T_NATIVE_LLONG, &n) + sc_wr_attr(g, "Nclusters_Total", H5T_NATIVE_LLONG, &n) + sc_wr_attr(g, "NumFiles", H5T_NATIVE_LLONG, &one);
        bad += sc_wr_attr(g, which ? "ProgenitorCatalogueNumber" : "DescendantCatalogueNumber", H5T_NATIVE_LLONG, &other);
        H5Gclose(g);
        g = H5Gcreate2(f, "/Cluster", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        std::vector<long long> nr((size_t)n + 1), fl((size_t)n + 1), ds((size_t)n + 1);
        for(long long q = 0; q < n; q++) {nr[q] = q; fl[q] = which ? L.prog_fallback[q] : L.desc_fallback[q]; ds[q] = which ? 0 : L.dissolved[q];}
        bad += sc_wr(g, "ClusterNr", H5T_NATIVE_LLONG, nr.data(), n, 1);
        if(which == 0)
        {
            bad += sc_wr(g, "DescClusterNr", H5T_NATIVE_LLONG, L.desc.data(), n, 1) + sc_wr(g, "FirstDescClusterNr", H5T_NATIVE_LLONG, L.first_desc.data(), n, 1);
            bad += sc_wr(g, "NextProgClusterNr", H5T_NATIVE_LLONG, L.next_prog.data(), n, 1) + sc_wr(g, "DescByFallback", H5T_NATIVE_LLONG, fl.data(), n, 1) + sc_wr(g, "Dissolved", H5T_NATIVE_LLONG, ds.data(), n, 1);
        }
        else
        {
            bad += sc_wr(g, "ProgClusterNr", H5T_NATIVE_LLONG, L.prog.data(), n, 1) + sc_wr(g, "FirstProgClusterNr", H5T_NATIVE_LLONG, L.first_prog.data(), n, 1);
            bad += sc_wr(g, "NextDescClusterNr", H5T_NATIVE_LLONG, L.next_desc.data(), n, 1) + sc_wr(g, "ProgByFallback", H5T_NATIVE_LLONG, fl.data(), n, 1);
        }
        H5Gclose(g); H5Fclose(f);
    }
    return bad;
}

#endif
