/* KETJU run parameters; included in struct global_data_all_processes */
  double KetjuRegionRadius;         /*!< physical distance below which two centres are always in one region; scale of the other rules [code units] */
  double KetjuMinStarMass;          /*!< smallest mass of a star that is a region centre [code units]; 0: no star is one */
  double KetjuIntegrationTolerance; /*!< relative tolerance of the MSTAR integration */
  int    KetjuUseStarStarSoftening; /*!< 1: the gravitational softening also acts between the stars of a region */
  int    KetjuMaxStepCount;         /*!< largest number of steps of one MSTAR integration; 0: no limit */
#ifdef KETJU_PN_REMNANTS
  int    KetjuPNTerms;              /*!< post-Newtonian terms between compact remnants: the bits of MSTAR's PN flags (ketju_PN_flags) */
  int    KetjuMergerKicks;          /*!< 1: two compact remnants that merge give the product the recoil of MSTAR's fit */
#endif
