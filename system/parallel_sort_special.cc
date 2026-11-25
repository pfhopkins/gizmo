#include <mpi.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <sys/time.h>
#include <sys/resource.h>
#include <unistd.h>
#include <signal.h>
#include <gsl/gsl_rng.h>

#include "../declarations/allvars.h"
#include "../core/proto.h"


/*!
 * This file was originally part of the GADGET3 code by Volker Springel. Minor modifications for updated variable
 * and memory structures in GIZMO by Phil Hopkins.
 */

