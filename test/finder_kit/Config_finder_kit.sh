FOF
FOF_PRIMARY_LINK_TYPES=2            # dark matter (type 1) links the groups
FOF_SECONDARY_LINK_TYPES=1+4+8+16   # gas, types 2 and 3 (old disk and bulge stars of merger ICs) and new stars attach to the nearest dark-matter particle; a ZOOM: 1+16 (types 2, 3 are low-resolution dark matter there)
FOF_UNIQUE_KEY_CHECK                # stop if a (ID, child) key is not unique (convert.py stops on duplicates: keys must persist between snapshots)
SUBFIND_HBT                         # subhaloes (structure/hbt/)
SUBFIND_HBT_FIXED_SOFTENING         # binding energies with the softening of each type from the parameter file (no adaptive kernels in a snapshot)
SUBCLUSTER                          # star clusters of type-4 stars (structure/subcluster/); options in Template_Config.sh
SUBCLOUD                            # gas clouds (structure/subcloud/); without SGCHEM only the density-only selection finds clouds
GALSF                               # star formation times are read: cluster ages, young mass, stellar mass formed in clouds
METALS                              # one metallicity per particle (total Z; convert.py keeps column 0)
OPENMP                              # threads: the unbinding of the largest group runs on them (about 5x faster with 4)
#BOX_PERIODIC                       # only for a periodic (cosmological) box
#LINKLENGTH=0.2                     # FOF linking length in mean dark-matter spacings for the Omega of the parameter file (preflight.py prints it in kpc/h)
