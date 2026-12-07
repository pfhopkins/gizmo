/* Start-up record and check of the installed stellar-evolution tables (no pinned version): each file against the hash its
 * install recorded (stella_tables.stamp of scripts/get_stella_tables.sh), the stella-tables commit printed; the same check
 * as for the chemistry tables, galaxy_sf/stella_tables_check.h. */

#include <string>
#include <vector>
#include "../declarations/allvars.h"
#include "stellar_evolution_tables.h"
#include "stella_tables_check.h"

#ifdef GALSF_RESOLVEDISM_STELLAR_TABLES
int stellar_tables_verify(const std::vector<std::string> &paths) {return stella_tables_verify(paths);}
#endif /* GALSF_RESOLVEDISM_STELLAR_TABLES */
