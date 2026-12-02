/* Copyright (c) 2026 Ulrich Steinwandel
   Author: Ulrich Steinwandel (uli@mpa-garching.mpg.de) */
#include <mpi.h>
#include <stdio.h>
#include <string.h>
#include <vector>
#include <algorithm>
#include <functional>
#include "../declarations/allvars.h"
#include "../core/proto.h"
#ifdef SGCHEM
#include "../cooling/sgchem/sgchem_consts.h"
#endif

/* GALSF_SINGLE_STARS_BIRTH_RECORDS: one record per single star at formation (when the gas collection gives it its mass), kept on
   the rank that formed it, carried in that rank's restart file, and gathered into <OutputDir>/birth_records_NNN.hdf5 at each
   snapshot (the stars formed since the previous one). A run continued from restart files after a snapshot replays from the last
   restart file and rewrites the same file number, so no record is lost or written twice. SN ejecta cells
   (GALSF_SINGLE_STARS_SN_EJECTA_CELL) get a record too, in the group SNEjectaCells: their key comes from a gas template, so the flow
   tables (scripts/baryon_flow_tables.py) need it to class the cell as gas made by its star. */
#ifdef GALSF_SINGLE_STARS_BIRTH_RECORDS

#ifdef GALSF_SINGLE_STARS_METAL_ORIGIN_TRACERS
#define BR_NORIGIN GALSF_SINGLE_STARS_METAL_ORIGIN_NSLOTS
#else
#define BR_NORIGIN 4 /* written as zeros: the build has no origin labels */
#endif

struct single_star_birth_record {
    double time;                           /* All.Time at formation (scale factor in cosmological runs) */
    unsigned long long id, child, parent_id, parent_child; /* the star's key (ID, child) and the spawning cell's key */
    long long generation;                  /* the star's ID_generation at formation */
    double mass_drawn_msun, mass;          /* IMF mass [Msun]; mass collected from the donor cells [code] */
    double pos[3], vel[3];                 /* comoving code position; physical peculiar velocity [code] */
    double density, temperature, x_h2, x_hp, pressure; /* parent cell: physical density [code], T [K] (0 without SGCHEM), H2 and H+ per H (-1 without SGCHEM), comoving pressure [code] */
    double metals[NUM_METAL_SPECIES];      /* the star's mass-weighted donor composition, layout as P[].Metallicity */
    double origin[BR_NORIGIN];             /* origin labels: the star's (GALSF_SINGLE_STARS_ORIGIN_LABELS_THROUGH_STARS), else the parent cell's slots 0-3 */
    long long host[3];                     /* subhalo, cloud, cluster of the latest catalogue; -1: filled afterwards (scripts/baryon_flow_tables.py) */
    long long kind;                        /* 0: a star; 1: an SN ejecta cell (key = the cell's, parent = the star's, mass = the cell's) */
};

static std::vector<struct single_star_birth_record> BirthRecords; /* this rank's records since the last snapshot */

void single_star_birth_record_add(int i, int iparent, double M_drawn_solar, double rho_form)
{
    struct single_star_birth_record r; memset(&r, 0, sizeof(r));
    r.time = All.Time; r.id = P[i].ID; r.child = P[i].ID_child_number; r.generation = P[i].ID_generation;
    r.parent_id = (iparent >= 0) ? P[iparent].ID : 0; r.parent_child = (iparent >= 0) ? P[iparent].ID_child_number : 0;
    r.mass_drawn_msun = M_drawn_solar; r.mass = P[i].Mass;
    for(int k = 0; k < 3; k++) {r.pos[k] = P[i].Pos[k]; r.vel[k] = P[i].Vel[k] / All.cf_atime;}
    r.density = rho_form * All.cf_a3inv; r.temperature = 0; r.x_h2 = r.x_hp = -1; r.pressure = -1;
    if(iparent >= 0 && P[iparent].Type == 0) {
        r.pressure = CellP[iparent].Pressure;
#ifdef SGCHEM
        r.temperature = CellP[iparent].Temp; r.x_h2 = CellP[iparent].TracAbund[IH2]; r.x_hp = CellP[iparent].TracAbund[IHP];
#endif
    }
    for(int k = 0; k < NUM_METAL_SPECIES; k++) {r.metals[k] = P[i].Metallicity[k];}
#if defined(GALSF_SINGLE_STARS_ORIGIN_LABELS_THROUGH_STARS)
    for(int k = 0; k < BR_NORIGIN; k++) {r.origin[k] = P[i].Metallicity[GALSF_SINGLE_STARS_METAL_ORIGIN_OFFSET + k];}
#elif defined(GALSF_SINGLE_STARS_METAL_ORIGIN_TRACERS)
    if(iparent >= 0 && P[iparent].Type == 0) {for(int k = 0; k < BR_NORIGIN; k++) {r.origin[k] = P[iparent].Metallicity[GALSF_SINGLE_STARS_METAL_ORIGIN_OFFSET + k];}}
#endif
    r.host[0] = r.host[1] = r.host[2] = -1;
    BirthRecords.push_back(r);
}

void single_star_birth_record_ejecta_cell(int j, int i)
{
    struct single_star_birth_record r; memset(&r, 0, sizeof(r));
    r.kind = 1; r.time = All.Time; r.id = P[j].ID; r.child = P[j].ID_child_number; r.generation = P[j].ID_generation;
    r.parent_id = P[i].ID; r.parent_child = P[i].ID_child_number; r.mass = P[j].Mass;
    for(int k = 0; k < 3; k++) {r.pos[k] = P[j].Pos[k]; r.vel[k] = P[j].Vel[k] / All.cf_atime;}
    for(int k = 0; k < NUM_METAL_SPECIES; k++) {r.metals[k] = P[j].Metallicity[k];}
    for(int k = 0; k < 3; k++) {r.host[k] = -1;}
    BirthRecords.push_back(r);
}

size_t single_star_birth_records_record_size(void) {return sizeof(struct single_star_birth_record);}
size_t single_star_birth_records_restart_bytes(void) {return BirthRecords.size() * sizeof(struct single_star_birth_record);}
void *single_star_birth_records_restart_buffer(size_t nbytes) {BirthRecords.resize(nbytes / sizeof(struct single_star_birth_record)); return BirthRecords.data();}

static void br_write(hid_t f, const char *name, hid_t type, const void *buf, hsize_t n, hsize_t dim)
{
    hsize_t d[2] = {n, dim}; hid_t s = H5Screate_simple((dim > 1) ? 2 : 1, d, NULL);
    hid_t ds = H5Dcreate2(f, name, type, s, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if(n > 0) {H5Dwrite(ds, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf);}
    H5Dclose(ds); H5Sclose(s);
}

void single_star_birth_records_write(int num)
{
    typedef struct single_star_birth_record rec;
    int nloc = (int)BirthRecords.size(); std::vector<int> cnt(NTask);
    MPI_Gather(&nloc, 1, MPI_INT, cnt.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
    long long ntot = 0; std::vector<int> bc(NTask), bo(NTask); int too_big = 0;
    if(ThisTask == 0) {
        for(int t = 0; t < NTask; t++) {
            if((ntot + cnt[t]) * (long long)sizeof(rec) > 2147483647LL) {too_big = 1; break;}
            bo[t] = (int)(ntot * sizeof(rec)); bc[t] = cnt[t] * (int)sizeof(rec); ntot += cnt[t];
        }
    }
    MPI_Bcast(&too_big, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if(too_big) {if(ThisTask == 0) {printf("BIRTH RECORDS: more than 2 GB of records per snapshot\n");} endrun(1231); return;}
    std::vector<rec> all(ThisTask == 0 ? ntot : 0);
    MPI_Gatherv(BirthRecords.data(), nloc * (int)sizeof(rec), MPI_BYTE, all.data(), bc.data(), bo.data(), MPI_BYTE, 0, MPI_COMM_WORLD);
    BirthRecords.clear(); BirthRecords.shrink_to_fit();
    if(ThisTask != 0) {return;}
    std::sort(all.begin(), all.end(), [](const rec &a, const rec &b) { /* order independent of the rank count */
        if(a.kind != b.kind) {return a.kind < b.kind;} if(a.time != b.time) {return a.time < b.time;} if(a.id != b.id) {return a.id < b.id;} return a.child < b.child;});
    std::vector<rec> ej; /* SN ejecta cells: their own group */
    {size_t ns = 0; while(ns < all.size() && all[ns].kind == 0) {ns++;} ej.assign(all.begin() + ns, all.end()); all.resize(ns); ntot = (long long)ns;}
    char fname[DEFAULT_PATH_BUFFERSIZE_TOUSE]; snprintf(fname, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/birth_records_%03d.hdf5", All.OutputDir, num);
    hid_t f = H5Fcreate(fname, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if(f < 0) {printf("BIRTH RECORDS: cannot create %s, the records of this output are lost\n", fname); return;}
    const hsize_t n = (hsize_t)ntot;
    std::vector<double> d; std::vector<unsigned long long> u; std::vector<long long> l;
    auto col_d = [&](const char *name, int dim, std::function<double(const rec &, int)> g) {
        d.resize(n * dim); for(hsize_t r = 0; r < n; r++) {for(int k = 0; k < dim; k++) {d[r * dim + k] = g(all[r], k);}}
        br_write(f, name, H5T_NATIVE_DOUBLE, d.data(), n, dim);};
    auto col_u = [&](const char *name, std::function<unsigned long long(const rec &)> g) {
        u.resize(n); for(hsize_t r = 0; r < n; r++) {u[r] = g(all[r]);} br_write(f, name, H5T_NATIVE_ULLONG, u.data(), n, 1);};
    auto col_l = [&](const char *name, int dim, std::function<long long(const rec &, int)> g) {
        l.resize(n * dim); for(hsize_t r = 0; r < n; r++) {for(int k = 0; k < dim; k++) {l[r * dim + k] = g(all[r], k);}}
        br_write(f, name, H5T_NATIVE_LLONG, l.data(), n, dim);};
    col_d("FormationTime", 1, [](const rec &r, int) {return r.time;});
    col_u("ParticleIDs", [](const rec &r) {return r.id;});
    col_u("ParticleChildIDsNumber", [](const rec &r) {return r.child;});
    col_l("ParticleIDGenerationNumber", 1, [](const rec &r, int) {return r.generation;});
    col_u("ParentIDs", [](const rec &r) {return r.parent_id;});
    col_u("ParentChildIDsNumber", [](const rec &r) {return r.parent_child;});
    col_d("BirthMassIMF_Msun", 1, [](const rec &r, int) {return r.mass_drawn_msun;});
    col_d("BirthMass", 1, [](const rec &r, int) {return r.mass;});
    col_d("Coordinates", 3, [](const rec &r, int k) {return r.pos[k];});
    col_d("PeculiarVelocity", 3, [](const rec &r, int k) {return r.vel[k];});
    col_d("GasDensityPhysical", 1, [](const rec &r, int) {return r.density;});
    col_d("GasTemperature", 1, [](const rec &r, int) {return r.temperature;});
    col_d("GasH2Fraction", 1, [](const rec &r, int) {return r.x_h2;});
    col_d("GasHIIFraction", 1, [](const rec &r, int) {return r.x_hp;});
    col_d("GasPressure", 1, [](const rec &r, int) {return r.pressure;});
    col_d("Metallicity", NUM_METAL_SPECIES, [](const rec &r, int k) {return r.metals[k];});
    col_d("MetalOrigin", BR_NORIGIN, [](const rec &r, int k) {return r.origin[k];});
    col_l("HostSubhaloNr", 1, [](const rec &r, int) {return r.host[0];});
    col_l("HostCloudNr", 1, [](const rec &r, int) {return r.host[1];});
    col_l("HostClusterNr", 1, [](const rec &r, int) {return r.host[2];});
    {
        hid_t g = H5Gcreate2(f, "SNEjectaCells", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT); const hsize_t ne = ej.size();
        std::vector<double> t(ne), m(ne); std::vector<unsigned long long> a1(ne), a2(ne), a3(ne), a4(ne);
        for(hsize_t r = 0; r < ne; r++) {t[r] = ej[r].time; m[r] = ej[r].mass; a1[r] = ej[r].id; a2[r] = ej[r].child; a3[r] = ej[r].parent_id; a4[r] = ej[r].parent_child;}
        br_write(g, "Time", H5T_NATIVE_DOUBLE, t.data(), ne, 1); br_write(g, "Mass", H5T_NATIVE_DOUBLE, m.data(), ne, 1);
        br_write(g, "ParticleIDs", H5T_NATIVE_ULLONG, a1.data(), ne, 1); br_write(g, "ParticleChildIDsNumber", H5T_NATIVE_ULLONG, a2.data(), ne, 1);
        br_write(g, "StarIDs", H5T_NATIVE_ULLONG, a3.data(), ne, 1); br_write(g, "StarChildIDsNumber", H5T_NATIVE_ULLONG, a4.data(), ne, 1);
        H5Gclose(g);
    }
    hid_t sa = H5Screate(H5S_SCALAR);
    hid_t a = H5Acreate2(f, "Time", H5T_NATIVE_DOUBLE, sa, H5P_DEFAULT, H5P_DEFAULT); H5Awrite(a, H5T_NATIVE_DOUBLE, &All.Time); H5Aclose(a);
    a = H5Acreate2(f, "NumRecords", H5T_NATIVE_LLONG, sa, H5P_DEFAULT, H5P_DEFAULT); H5Awrite(a, H5T_NATIVE_LLONG, &ntot); H5Aclose(a);
    int nslot = BR_NORIGIN; a = H5Acreate2(f, "NumOriginSlots", H5T_NATIVE_INT, sa, H5P_DEFAULT, H5P_DEFAULT); H5Awrite(a, H5T_NATIVE_INT, &nslot); H5Aclose(a);
    H5Sclose(sa); H5Fclose(f);
    printf("BIRTH RECORDS: %lld stars formed since the previous snapshot -> %s\n", ntot, fname);
}
#endif
