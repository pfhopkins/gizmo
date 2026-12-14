/* hbt_parents: the group finder's own key functions (src/structure/hbt/hbt_key.h) on keys from snapshots.
   hbt_parents lineage TABLE QUERY OUT: TABLE and QUERY hold "id child" per line; for every QUERY key OUT gets the TABLE key that
   hbt_key_find_lineage returns (the key itself or its parent's), or "-1".
   hbt_parents parent QUERY OUT: OUT gets "1 id child" with the parent key from hbt_key_parent, or "0". */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "structure/hbt/hbt_key.h"

static std::vector<hbt_key_t> read_keys(const char *name)
{
    std::vector<hbt_key_t> v; FILE *f = fopen(name, "r"); unsigned long long a, c;
    if(!f) {exit(2);}
    while(fscanf(f, "%llu %llu", &a, &c) == 2) {v.push_back(hbt_key_make(a, c));}
    fclose(f); return v;
}
static int cmp(const void *a, const void *b) {return hbt_key_cmp(*(const hbt_key_t *) a, *(const hbt_key_t *) b);}

int main(int argc, char **argv)
{
    if(argc < 4) {return 2;}
    FILE *out = fopen(argv[argc - 1], "w");
    if(!out) {return 2;}
    if(!strcmp(argv[1], "lineage") && argc == 5)
    {
        std::vector<hbt_key_t> t = read_keys(argv[2]), q = read_keys(argv[3]);
        qsort(t.data(), t.size(), sizeof(hbt_key_t), cmp);
        for(const hbt_key_t &k : q)
        {
            const long j = hbt_key_find_lineage(t.data(), (long) t.size(), k);
            if(j < 0) {fprintf(out, "-1\n");} else {fprintf(out, "%llu %llu\n", (unsigned long long) t[j].id, (unsigned long long) t[j].child);}
        }
    }
    else if(!strcmp(argv[1], "parent") && argc == 4)
    {
        for(const hbt_key_t &k : read_keys(argv[2]))
        {
            hbt_key_t p;
            if(hbt_key_parent(k, &p)) {fprintf(out, "1 %llu %llu\n", (unsigned long long) p.id, (unsigned long long) p.child);} else {fprintf(out, "0\n");}
        }
    }
    else {return 2;}
    fclose(out);
    return 0;
}
