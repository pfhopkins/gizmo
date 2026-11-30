#ifndef SUBCLOUD_IO_H
#define SUBCLOUD_IO_H
/* subcloud_tab_NNN.hdf5: the SUBCLOUD catalogue of one output, and the link files subcloud_desc_PPP.hdf5 /
   subcloud_prog_NNN.hdf5 between two catalogues. Serial HDF5 through the helpers of the cluster catalogue
   (structure/subcluster/subcluster_io.h). Conventions as the other catalogues: lengths comoving code units, velocities
   physical peculiar, masses code units, energies physical code units; keys are (ID, child number) pairs.
   /Header      Time, Redshift, BoxSize, HydrogenMassFraction, Nclouds_Total, Nmembers_Total, Nstars_Total,
                Nselected_InGroups, MassSelected_InGroups, Nselected_AllCells, MassSelected_AllCells (-1: not counted),
                Nsets_Searched, Nsets_Skipped (fewer selected cells than the minimum), Nsets_Failed (span half the box),
                Nlinked_Groups (linked sets before the minimum), Nprevious_Clouds, MembersLinkedByOwnKey,
                MembersLinkedByAncestor, KeysAtGenerationLimit (gas cells and stars with child bit 30 set: the
                lineage of their descendants is no longer unique), PreviousCatalogue, ClusterCatalogue
   /Parameters  one attribute per parameter (subcloud_param_list)
   /Cloud       CloudLen, CloudOffset, CloudNstars, CloudStarOffset, CloudNclusters, CloudHostSubhaloNr (-1: gas bound to
                no subhalo), CloudHostGroupNr, CloudPrevNr (-1: none), CloudBoundFlag, CloudMass, CloudMassH2, CloudRadius,
                CloudHalfmassRad, CloudVelDisp, CloudEnergyKinetic, CloudEnergyThermal, CloudEnergyPotential,
                CloudVirialParameter, CloudDensityMean, CloudDensityMax, CloudTemperatureMean, CloudMetallicityMean,
                CloudStellarMass, CloudHostMassFraction, CloudPos, CloudCM, CloudVel, CloudDensestKey, CloudHostMostBoundKey
   /IDs         ParticleIDs, ParticleChildIDsNumber, ParticleIDGenerationNumber, ParticleMass: member cells, cloud after cloud, densest first
   /Stars       ParticleIDs, ParticleChildIDsNumber: the stars inside, cloud after cloud, in key order
   /Clusters    ClusterCloudNr: per cluster of ClusterCatalogue, the cloud it is inside (-1: none) */
#include <string>
#include <vector>
#include <utility>
#include "../subcluster/subcluster_io.h"
#include "subcloud_track.h"

struct subcloud_file
{
    double time = 0, redshift = 0, boxsize = 0, xh = 0, mselected = 0, mselected_all = -1;
    sc_int nselected = 0, nselected_all = -1, nsets_searched = 0, nsets_skipped = 0, nsets_failed = 0, nlinked = 0, nprevious = 0, nexact = 0, nlineage = 0, ngenlimit = 0;
    std::string previous, clusters;
    std::vector<std::pair<std::string, double> > params;
    std::vector<sc_int> len, offset, nstars, staroffset, nclusters, host_sub, host_group, prev_nr, bound;
    std::vector<double> mass, mass_h2, rrms, rhalf, sigma, ekin, etherm, epot, alpha, nh_mean, nh_max, temp_mean, metal_mean, stellar_mass, host_frac;
    std::vector<double> pos, cm, vel;              /* 3 per cloud */
    std::vector<sc_uint> densest, host_mostbound;  /* 2 per cloud: ID, child */
    std::vector<sc_uint> id, child; std::vector<double> pmass; std::vector<sc_int> pgen;
    std::vector<sc_uint> sid, schild;
    std::vector<sc_int> cluster_cloud;
};

/* names and values of all parameters, in file order; lengths and masses as given (physical code units) */
static inline std::vector<std::pair<std::string, double> > subcloud_param_list(const subcloud_params &sp, const hbt_unbind_params &up, const hbt_tree_params &tp)
{
    std::vector<std::pair<std::string, double> > v;
    auto add = [&v](const char *name, double x) {v.push_back(std::make_pair(std::string(name), x));};
    add("MinDensityNH", sp.min_nh); add("MinH2Fraction", sp.min_fh2); add("MaxTemperature", sp.max_temp); add("LinkMode", sp.link_mode); add("LinkFactor", sp.link_factor);
    add("LinkMaxPhysical", sp.link_max); add("LinkLengthPhysical", sp.link_length); add("MinCells", (double)sp.min_cells); add("MinMass", sp.min_mass);
    add("SearchWholeGroup", sp.whole_group); add("MinSharedFraction", sp.min_shared_fraction); add("Lineage", sp.lineage); add("ClusterMinFraction", sp.cluster_min_fraction);
    add("GravityConstant", up.G); add("TreeTheta", tp.theta); add("TreeLeafSize", tp.leaf_size); add("TreeDirectBelow", (double)tp.direct_below);
    return v;
}

static inline std::vector<std::pair<const char *, std::vector<double> subcloud_file::*> > subcloud_cloud_doubles(void)
{
    typedef std::pair<const char *, std::vector<double> subcloud_file::*> e;
    return {e("CloudMass", &subcloud_file::mass), e("CloudMassH2", &subcloud_file::mass_h2), e("CloudRadius", &subcloud_file::rrms), e("CloudHalfmassRad", &subcloud_file::rhalf),
            e("CloudVelDisp", &subcloud_file::sigma), e("CloudEnergyKinetic", &subcloud_file::ekin), e("CloudEnergyThermal", &subcloud_file::etherm), e("CloudEnergyPotential", &subcloud_file::epot),
            e("CloudVirialParameter", &subcloud_file::alpha), e("CloudDensityMean", &subcloud_file::nh_mean), e("CloudDensityMax", &subcloud_file::nh_max),
            e("CloudTemperatureMean", &subcloud_file::temp_mean), e("CloudMetallicityMean", &subcloud_file::metal_mean), e("CloudStellarMass", &subcloud_file::stellar_mass),
            e("CloudHostMassFraction", &subcloud_file::host_frac)};
}
static inline std::vector<std::pair<const char *, std::vector<sc_int> subcloud_file::*> > subcloud_cloud_ints(void)
{
    typedef std::pair<const char *, std::vector<sc_int> subcloud_file::*> e;
    return {e("CloudLen", &subcloud_file::len), e("CloudOffset", &subcloud_file::offset), e("CloudNstars", &subcloud_file::nstars), e("CloudStarOffset", &subcloud_file::staroffset),
            e("CloudNclusters", &subcloud_file::nclusters), e("CloudHostSubhaloNr", &subcloud_file::host_sub), e("CloudHostGroupNr", &subcloud_file::host_group),
            e("CloudPrevNr", &subcloud_file::prev_nr), e("CloudBoundFlag", &subcloud_file::bound)};
}

/* 0 if f is consistent (per-cloud arrays of one length, offsets and lengths match the lists), else the number of problems */
static inline int subcloud_file_check(const subcloud_file &f)
{
    const size_t nc = f.len.size(); int bad = 0;
    for(const auto &e : subcloud_cloud_doubles()) {if((f.*(e.second)).size() != nc) {bad++;}}
    for(const auto &e : subcloud_cloud_ints()) {if((f.*(e.second)).size() != nc) {bad++;}}
    if(f.pos.size() != 3 * nc || f.cm.size() != 3 * nc || f.vel.size() != 3 * nc || f.densest.size() != 2 * nc || f.host_mostbound.size() != 2 * nc) {bad++;}
    if(f.id.size() != f.child.size() || f.id.size() != f.pmass.size() || f.id.size() != f.pgen.size() || f.sid.size() != f.schild.size()) {bad++;}
    sc_int run = 0, srun = 0;
    for(size_t c = 0; c < nc && bad == 0; c++) {if(f.offset[c] != run || f.len[c] < 0 || f.staroffset[c] != srun || f.nstars[c] < 0) {bad++;} run += f.len[c]; srun += f.nstars[c];}
    if(bad == 0 && (run != (sc_int)f.id.size() || srun != (sc_int)f.sid.size())) {bad++;}
    return bad;
}

static inline int subcloud_wr_string(hid_t g, const char *name, const std::string &s)
{
    const hid_t st = H5Tcopy(H5T_C_S1); H5Tset_size(st, s.size() + 1);
    const int bad = sc_wr_attr(g, name, st, s.c_str()); H5Tclose(st);
    return bad;
}

/* writes the catalogue; returns 0, or nonzero if f is inconsistent or a call failed */
static inline int subcloud_write(const char *fname, const subcloud_file &f)
{
    if(subcloud_file_check(f) != 0) {return 2;}
    const hid_t file = H5Fcreate(fname, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if(file < 0) {return 1;}
    int bad = 0; const hsize_t nc = f.len.size();
    hid_t g = H5Gcreate2(file, "/Header", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    const sc_int ncl = (sc_int)nc, nmem = (sc_int)f.id.size(), nst = (sc_int)f.sid.size();
    bad += sc_wr_attr(g, "Time", H5T_NATIVE_DOUBLE, &f.time) + sc_wr_attr(g, "Redshift", H5T_NATIVE_DOUBLE, &f.redshift) + sc_wr_attr(g, "BoxSize", H5T_NATIVE_DOUBLE, &f.boxsize);
    bad += sc_wr_attr(g, "HydrogenMassFraction", H5T_NATIVE_DOUBLE, &f.xh);
    bad += sc_wr_attr(g, "Nclouds_Total", H5T_NATIVE_LLONG, &ncl) + sc_wr_attr(g, "Nmembers_Total", H5T_NATIVE_LLONG, &nmem) + sc_wr_attr(g, "Nstars_Total", H5T_NATIVE_LLONG, &nst);
    bad += sc_wr_attr(g, "Nselected_InGroups", H5T_NATIVE_LLONG, &f.nselected) + sc_wr_attr(g, "MassSelected_InGroups", H5T_NATIVE_DOUBLE, &f.mselected);
    bad += sc_wr_attr(g, "Nselected_AllCells", H5T_NATIVE_LLONG, &f.nselected_all) + sc_wr_attr(g, "MassSelected_AllCells", H5T_NATIVE_DOUBLE, &f.mselected_all);
    bad += sc_wr_attr(g, "Nsets_Searched", H5T_NATIVE_LLONG, &f.nsets_searched) + sc_wr_attr(g, "Nsets_Skipped", H5T_NATIVE_LLONG, &f.nsets_skipped) + sc_wr_attr(g, "Nsets_Failed", H5T_NATIVE_LLONG, &f.nsets_failed);
    bad += sc_wr_attr(g, "Nlinked_Groups", H5T_NATIVE_LLONG, &f.nlinked) + sc_wr_attr(g, "Nprevious_Clouds", H5T_NATIVE_LLONG, &f.nprevious);
    bad += sc_wr_attr(g, "MembersLinkedByOwnKey", H5T_NATIVE_LLONG, &f.nexact) + sc_wr_attr(g, "MembersLinkedByAncestor", H5T_NATIVE_LLONG, &f.nlineage) + sc_wr_attr(g, "KeysAtGenerationLimit", H5T_NATIVE_LLONG, &f.ngenlimit);
    bad += subcloud_wr_string(g, "PreviousCatalogue", f.previous) + subcloud_wr_string(g, "ClusterCatalogue", f.clusters);
    H5Gclose(g);
    g = H5Gcreate2(file, "/Parameters", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    for(const auto &p : f.params) {bad += sc_wr_attr(g, p.first.c_str(), H5T_NATIVE_DOUBLE, &p.second);}
    H5Gclose(g);
    g = H5Gcreate2(file, "/Cloud", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    for(const auto &e : subcloud_cloud_ints()) {bad += sc_wr(g, e.first, H5T_NATIVE_LLONG, (f.*(e.second)).data(), nc, 1);}
    for(const auto &e : subcloud_cloud_doubles()) {bad += sc_wr(g, e.first, H5T_NATIVE_DOUBLE, (f.*(e.second)).data(), nc, 1);}
    bad += sc_wr(g, "CloudPos", H5T_NATIVE_DOUBLE, f.pos.data(), nc, 3) + sc_wr(g, "CloudCM", H5T_NATIVE_DOUBLE, f.cm.data(), nc, 3) + sc_wr(g, "CloudVel", H5T_NATIVE_DOUBLE, f.vel.data(), nc, 3);
    bad += sc_wr(g, "CloudDensestKey", H5T_NATIVE_ULLONG, f.densest.data(), nc, 2) + sc_wr(g, "CloudHostMostBoundKey", H5T_NATIVE_ULLONG, f.host_mostbound.data(), nc, 2);
    H5Gclose(g);
    g = H5Gcreate2(file, "/IDs", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    bad += sc_wr(g, "ParticleIDs", H5T_NATIVE_ULLONG, f.id.data(), f.id.size(), 1) + sc_wr(g, "ParticleChildIDsNumber", H5T_NATIVE_ULLONG, f.child.data(), f.child.size(), 1);
    bad += sc_wr(g, "ParticleMass", H5T_NATIVE_DOUBLE, f.pmass.data(), f.pmass.size(), 1) + sc_wr(g, "ParticleIDGenerationNumber", H5T_NATIVE_LLONG, f.pgen.data(), f.pgen.size(), 1);
    H5Gclose(g);
    g = H5Gcreate2(file, "/Stars", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    bad += sc_wr(g, "ParticleIDs", H5T_NATIVE_ULLONG, f.sid.data(), f.sid.size(), 1) + sc_wr(g, "ParticleChildIDsNumber", H5T_NATIVE_ULLONG, f.schild.data(), f.schild.size(), 1);
    H5Gclose(g);
    g = H5Gcreate2(file, "/Clusters", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    bad += sc_wr(g, "ClusterCloudNr", H5T_NATIVE_LLONG, f.cluster_cloud.data(), f.cluster_cloud.size(), 1);
    H5Gclose(g);
    if(H5Fclose(file) < 0) {bad++;}
    return bad;
}

/* what the next output needs of a catalogue: time, cloud lengths, offsets and masses, member keys and masses; returns 0 or nonzero on failure */
static inline int subcloud_read_previous(const char *fname, subcloud_file &f)
{
    const hid_t file = H5Fopen(fname, H5F_ACC_RDONLY, H5P_DEFAULT);
    if(file < 0) {return 1;}
    int bad = 0; f = subcloud_file();
    if(H5Lexists(file, "/Header", H5P_DEFAULT) <= 0 || H5Lexists(file, "/Cloud", H5P_DEFAULT) <= 0 || H5Lexists(file, "/IDs", H5P_DEFAULT) <= 0) {H5Fclose(file); return 1;}
    hid_t g = H5Gopen2(file, "/Header", H5P_DEFAULT);
    sc_int ncl = 0, nmem = 0;
    bad += sc_rd_attr(g, "Time", H5T_NATIVE_DOUBLE, &f.time) + sc_rd_attr(g, "Nclouds_Total", H5T_NATIVE_LLONG, &ncl) + sc_rd_attr(g, "Nmembers_Total", H5T_NATIVE_LLONG, &nmem);
    H5Gclose(g);
    g = H5Gopen2(file, "/Cloud", H5P_DEFAULT);
    bad += sc_rd(g, "CloudLen", H5T_NATIVE_LLONG, f.len, 1) + sc_rd(g, "CloudOffset", H5T_NATIVE_LLONG, f.offset, 1) + sc_rd(g, "CloudMass", H5T_NATIVE_DOUBLE, f.mass, 1);
    H5Gclose(g);
    g = H5Gopen2(file, "/IDs", H5P_DEFAULT);
    bad += sc_rd(g, "ParticleIDs", H5T_NATIVE_ULLONG, f.id, 1) + sc_rd(g, "ParticleChildIDsNumber", H5T_NATIVE_ULLONG, f.child, 1) + sc_rd(g, "ParticleMass", H5T_NATIVE_DOUBLE, f.pmass, 1) + sc_rd(g, "ParticleIDGenerationNumber", H5T_NATIVE_LLONG, f.pgen, 1);
    H5Gclose(g);
    H5Fclose(file);
    if(bad) {return bad;}
    if((sc_int)f.len.size() != ncl || f.offset.size() != f.len.size() || f.mass.size() != f.len.size() || (sc_int)f.id.size() != nmem || f.child.size() != f.id.size() || f.pmass.size() != f.id.size() || f.pgen.size() != f.id.size()) {return 1;}
    sc_int run = 0;
    for(size_t c = 0; c < f.len.size(); c++) {if(f.offset[c] != run || f.len[c] < 0) {return 1;} run += f.len[c];}
    return (run == nmem) ? 0 : 1;
}

/* link files in GADGET-4's scheme: which = 0 writes subcloud_desc (per previous cloud), 1 writes subcloud_prog (per current cloud) */
static inline int subcloud_write_links(const char *fname, int which, const subcloud_link_result &r, long long other_number, const subcloud_params &sp)
{
    const hid_t file = H5Fcreate(fname, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if(file < 0) {return 1;}
    int bad = 0; const sc_int nobj = (sc_int)(which ? r.prog.size() : r.desc.size()); const double fmin = sp.min_shared_fraction, lin = sp.lineage;
    hid_t g = H5Gcreate2(file, "/Header", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    bad += sc_wr_attr(g, "Nclouds_Total", H5T_NATIVE_LLONG, &nobj) + sc_wr_attr(g, which ? "ProgenitorCatalogueNumber" : "DescendantCatalogueNumber", H5T_NATIVE_LLONG, &other_number);
    bad += sc_wr_attr(g, "MinSharedFraction", H5T_NATIVE_DOUBLE, &fmin) + sc_wr_attr(g, "Lineage", H5T_NATIVE_DOUBLE, &lin);
    H5Gclose(g);
    std::vector<sc_int> nr((size_t)nobj);
    for(sc_int i = 0; i < nobj; i++) {nr[i] = i;}
    g = H5Gcreate2(file, "/Cloud", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    bad += sc_wr(g, "CloudNr", H5T_NATIVE_LLONG, nr.data(), nobj, 1);
    if(which == 0)
    {
        bad += sc_wr(g, "DescCloudNr", H5T_NATIVE_LLONG, r.desc.data(), nobj, 1) + sc_wr(g, "FirstDescCloudNr", H5T_NATIVE_LLONG, r.first_desc.data(), nobj, 1) + sc_wr(g, "NextProgCloudNr", H5T_NATIVE_LLONG, r.next_prog.data(), nobj, 1);
        bad += sc_wr(g, "DescSharedMass", H5T_NATIVE_DOUBLE, r.desc_shared.data(), nobj, 1) + sc_wr(g, "GasMassSurviving", H5T_NATIVE_DOUBLE, r.gas_surviving.data(), nobj, 1) + sc_wr(g, "StellarMassFormed", H5T_NATIVE_DOUBLE, r.stars_formed.data(), nobj, 1);
    }
    else
    {
        bad += sc_wr(g, "ProgCloudNr", H5T_NATIVE_LLONG, r.prog.data(), nobj, 1) + sc_wr(g, "FirstProgCloudNr", H5T_NATIVE_LLONG, r.first_prog.data(), nobj, 1) + sc_wr(g, "NextDescCloudNr", H5T_NATIVE_LLONG, r.next_desc.data(), nobj, 1);
        bad += sc_wr(g, "ProgSharedMass", H5T_NATIVE_DOUBLE, r.prog_shared.data(), nobj, 1);
    }
    H5Gclose(g);
    if(H5Fclose(file) < 0) {bad++;}
    return bad;
}

#endif
