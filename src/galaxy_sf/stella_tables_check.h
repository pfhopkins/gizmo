/* Copyright (c) 2026 Ulrich Steinwandel
 * Author: Ulrich Steinwandel (uli@mpa-garching.mpg.de) */
/* Startup record and check of the installed Stella tables: each file is checked against the hash its
 * install recorded (stella_tables.stamp next to the resolved file) and the stella-tables commit of that install is printed.
 * Hash definition as scripts/stella_tables_hash.py: HDF5 = sha256 over the datasets sorted by path (path, zero byte,
 * native-order data); other files = sha256 of the bytes. Tables come from scripts/get_stella_tables.sh; never fetched here. */
#ifndef STELLA_TABLES_CHECK_H
#define STELLA_TABLES_CHECK_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <string>
#include <vector>
#include <algorithm>
#include <hdf5.h>

struct StellaSha256 {
    uint32_t h[8]; uint64_t len; unsigned char buf[64]; size_t nbuf;
    StellaSha256() : len(0), nbuf(0) {
        static const uint32_t h0[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
        memcpy(h, h0, sizeof(h));
    }
    static uint32_t ror(uint32_t x, int n) {return (x >> n) | (x << (32 - n));}
    void block(const unsigned char *p) {
        static const uint32_t k[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
            0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
            0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
            0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
        uint32_t w[64], a[8];
        for(int i = 0; i < 16; i++) {w[i] = ((uint32_t)p[4*i] << 24) | ((uint32_t)p[4*i+1] << 16) | ((uint32_t)p[4*i+2] << 8) | p[4*i+3];}
        for(int i = 16; i < 64; i++) {
            uint32_t s0 = ror(w[i-15], 7) ^ ror(w[i-15], 18) ^ (w[i-15] >> 3), s1 = ror(w[i-2], 17) ^ ror(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        memcpy(a, h, sizeof(a));
        for(int i = 0; i < 64; i++) {
            uint32_t t1 = a[7] + (ror(a[4], 6) ^ ror(a[4], 11) ^ ror(a[4], 25)) + ((a[4] & a[5]) ^ (~a[4] & a[6])) + k[i] + w[i];
            uint32_t t2 = (ror(a[0], 2) ^ ror(a[0], 13) ^ ror(a[0], 22)) + ((a[0] & a[1]) ^ (a[0] & a[2]) ^ (a[1] & a[2]));
            for(int j = 7; j > 0; j--) {a[j] = a[j-1];}
            a[4] += t1; a[0] = t1 + t2;
        }
        for(int i = 0; i < 8; i++) {h[i] += a[i];}
    }
    void update(const void *data, size_t n) {
        const unsigned char *p = (const unsigned char *)data; len += n;
        while(n > 0) {
            size_t m = std::min(n, (size_t)64 - nbuf); memcpy(buf + nbuf, p, m); nbuf += m; p += m; n -= m;
            if(nbuf == 64) {block(buf); nbuf = 0;}
        }
    }
    std::string hex() {
        uint64_t bits = len * 8; unsigned char pad = 0x80, z = 0, l[8];
        update(&pad, 1); while(nbuf != 56) {update(&z, 1);}
        for(int i = 0; i < 8; i++) {l[i] = (unsigned char)(bits >> (56 - 8*i));}
        update(l, 8);
        char s[65]; for(int i = 0; i < 8; i++) {snprintf(s + 8*i, 9, "%08x", h[i]);}
        return std::string(s);
    }
};

/* every dataset reached by a hard link (the tables have one link per object), found with H5Lvisit (HDF5 >= 1.8) */
#if H5_VERSION_GE(1, 12, 0)
typedef H5L_info2_t stella_h5l_info_t;
#define STELLA_H5LVISIT H5Lvisit2
#else
typedef H5L_info_t stella_h5l_info_t;
#define STELLA_H5LVISIT H5Lvisit
#endif
static inline herr_t stella_tables_collect_dataset(hid_t g, const char *name, const stella_h5l_info_t *info, void *out)
{
    if(info->type != H5L_TYPE_HARD) {return 0;}
    hid_t o = H5Oopen(g, name, H5P_DEFAULT);
    if(o < 0) {return -1;}
    herr_t rc = 0;
    try {if(H5Iget_type(o) == H5I_DATASET) {((std::vector<std::string> *)out)->push_back(name);}} catch(...) {rc = -1;} /* no exception through the HDF5 library */
    H5Oclose(o);
    return rc;
}

/* content hash of one table file; "" if it cannot be read */
static inline std::string stella_tables_hash(const char *path)
{
    StellaSha256 sh;
    size_t n = strlen(path);
    if(n > 5 && strcmp(path + n - 5, ".hdf5") == 0) {
        hid_t f = H5Fopen(path, H5F_ACC_RDONLY, H5P_DEFAULT);
        if(f < 0) {return "";}
        std::vector<std::string> names;
        if(STELLA_H5LVISIT(f, H5_INDEX_NAME, H5_ITER_INC, stella_tables_collect_dataset, &names) < 0) {H5Fclose(f); return "";}
        std::sort(names.begin(), names.end());
        std::vector<char> data;
        for(const std::string &name : names) {
            /* every handle checked: a damaged file gives "" (a failed check), never an exception on rank 0 alone */
            hid_t d = H5Dopen2(f, name.c_str(), H5P_DEFAULT);
            hid_t t = (d >= 0) ? H5Dget_type(d) : -1;
            hid_t nt = (t >= 0) ? H5Tget_native_type(t, H5T_DIR_ASCEND) : -1;
            hid_t sp = (d >= 0) ? H5Dget_space(d) : -1;
            hssize_t npts = (sp >= 0) ? H5Sget_simple_extent_npoints(sp) : -1;
            size_t esz = (nt >= 0) ? H5Tget_size(nt) : 0;
            const bool ok = (d >= 0 && t >= 0 && nt >= 0 && sp >= 0 && npts >= 0 && esz > 0 && (size_t)npts <= ((size_t)1 << 40) / esz);
            herr_t rc = -1;
            if(ok) {
                try {data.resize((size_t)npts * esz);} catch(...) {data.clear(); npts = -1;}
                if(npts >= 0) {rc = data.empty() ? 0 : H5Dread(d, nt, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data());}
            }
            if(sp >= 0) {H5Sclose(sp);}
            if(nt >= 0) {H5Tclose(nt);}
            if(t >= 0) {H5Tclose(t);}
            if(d >= 0) {H5Dclose(d);}
            if(rc < 0) {H5Fclose(f); return "";}
            sh.update(name.c_str(), name.size() + 1); sh.update(data.data(), data.size());
        }
        H5Fclose(f);
    } else {
        FILE *fd = fopen(path, "rb");
        if(!fd) {return "";}
        std::vector<char> b(1 << 20); size_t m;
        while((m = fread(b.data(), 1, b.size(), fd)) > 0) {sh.update(b.data(), m);}
        fclose(fd);
    }
    return sh.hex();
}

/* stamp of the install holding path (symlinks resolved): its commit, the hash it recorded for base, whether it records hashes; false if no stamp */
static inline bool stella_tables_stamp(const char *path, const char *base, std::string &commit, std::string &hash, bool &hashes)
{
    char *rp = realpath(path, NULL);
    if(!rp) {return false;}
    std::string dir(rp); free(rp);
    size_t k = dir.rfind('/'); dir = (k == std::string::npos) ? std::string(".") : dir.substr(0, k);
    FILE *fd = fopen((dir + "/stella_tables.stamp").c_str(), "r");
    if(!fd) {return false;}
    char line[1024], h[256], b[512];
    while(fgets(line, sizeof(line), fd)) {
        if(strncmp(line, "stella-tables: ", 15) == 0) {commit = line + 15; commit.erase(commit.find_last_not_of(" \n\r") + 1);}
        if(sscanf(line, "hash: %255s %511s", h, b) == 2) {hashes = true; if(strcmp(b, base) == 0) {hash = h;}}
    }
    fclose(fd);
    return true;
}

/* root attribute build_environment of an HDF5 table (the stella-tables build environment); "" if absent */
static inline std::string stella_tables_build_env(const char *path)
{
    std::string out;
    size_t n = strlen(path);
    if(n <= 5 || strcmp(path + n - 5, ".hdf5") != 0) {return out;}
    hid_t f = H5Fopen(path, H5F_ACC_RDONLY, H5P_DEFAULT);
    if(f < 0) {return out;}
    if(H5Aexists(f, "build_environment") > 0) {
        hid_t a = H5Aopen(f, "build_environment", H5P_DEFAULT);
        hid_t t = (a >= 0) ? H5Aget_type(a) : -1;
        hid_t sp = (a >= 0) ? H5Aget_space(a) : -1;
        if(t >= 0 && sp >= 0 && H5Sget_simple_extent_npoints(sp) == 1 && H5Tget_class(t) == H5T_STRING) { /* one string: the buffers below hold one */
            const htri_t variable = H5Tis_variable_str(t);
            if(variable > 0) {
                hid_t m = H5Tcopy(H5T_C_S1); char *v = NULL;
                /* match the file's character set (h5py writes UTF-8): HDF5 has no ASCII<->UTF-8 conversion path */
                if(m >= 0 && H5Tset_size(m, H5T_VARIABLE) >= 0 && H5Tset_cset(m, H5Tget_cset(t)) >= 0 &&
                   H5Aread(a, m, &v) >= 0 && v) {out = v; H5free_memory(v);}
                if(m >= 0) {H5Tclose(m);}
            } else if(variable == 0) {
                const size_t sz = H5Tget_size(t);
                if(sz > 0 && sz <= ((size_t)1 << 20)) {
                    std::vector<char> b(sz + 1, 0);
                    if(H5Aread(a, t, b.data()) >= 0) {out = b.data();}
                }
            }
        }
        if(sp >= 0) {H5Sclose(sp);}
        if(t >= 0) {H5Tclose(t);}
        if(a >= 0) {H5Aclose(a);}
    }
    H5Fclose(f);
    return out;
}

/* 0 if every file can be read and matches the hash its install recorded; prints the stella-tables commit and hash of each. */
static inline int stella_tables_verify(const std::vector<std::string> &paths)
{
    int bad = 0;
    for(const std::string &p : paths) {
        const char *base = strrchr(p.c_str(), '/'); base = base ? base + 1 : p.c_str();
        std::string got = stella_tables_hash(p.c_str()), commit, want;
        bool hashes = false, st = stella_tables_stamp(p.c_str(), base, commit, want, hashes);
        if(got.empty()) {printf("STELLA TABLES: %s cannot be read; install with scripts/get_stella_tables.sh\n", p.c_str()); bad++; continue;}
        if(!st) {printf("STELLA TABLES: WARNING: no stella_tables.stamp next to %s: commit unknown and the file not checked against a recorded hash (custom or offline tables)\n", p.c_str());}
        if(commit.empty()) {commit = st ? "unknown (stamp without commit)" : "unknown (no stella_tables.stamp)";}
        if(hashes && want.empty()) {printf("STELLA TABLES: %s: its install (stella-tables %s) records hashes, none for this file\n", p.c_str(), commit.c_str()); bad++; continue;}
        if(!want.empty() && got != want) {
            printf("STELLA TABLES: %s has hash %s, its install (stella-tables %s) recorded %s\n", p.c_str(), got.c_str(), commit.c_str(), want.c_str());
            bad++; continue;
        }
        printf("STELLA TABLES: %s stella-tables %s hash %s%s\n", p.c_str(), commit.c_str(), got.c_str(), want.empty() ? " (install records no hashes)" : " ok");
        std::string env = stella_tables_build_env(p.c_str());
        if(!env.empty()) {printf("STELLA TABLES: %s built with %s\n", base, env.c_str());}
    }
    fflush(stdout);
    return bad;
}

#endif /* STELLA_TABLES_CHECK_H */
