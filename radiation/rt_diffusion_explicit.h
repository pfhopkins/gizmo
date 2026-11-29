/* --------------------------------------------------------------------------------- */
/* ... explicit radiation diffusion/flux transport evaluation ...
 *
 * For SPH, this relys on the (noisy and zeroth-order inconsistent) SPH second-derivative
 *  operator. So a large kernel is especially useful to minimize the systematic errors.
 *  For MFM/MFV methods, the consistent finite-volume formulation is used.
 *  In either case, since we solve the conduction equations explicitly, a stronger timestep
 *  restriction is necessary (since the equations are parabolic); this is in timestep.c
 *
 * This file was written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */
/* --------------------------------------------------------------------------------- */
#define RT_ENHANCED_NUMERICAL_DIFFUSION /* option which increases numerical diffusion, to get smoother solutions, if desired; akin to slopelimiters~0 model */
{
    // first define some variables needed regardless //
    double c_light_eff = C_LIGHT_CODE_REDUCED, rsol_corr = RSOL_CORRECTION_FACTOR_FOR_VELOCITY_TERMS;
#if defined(HYDRO_MESHLESS_FINITE_VOLUME)
    Vec3<double> v_frame = 0.5*(ParticleVel_j + local.ParticleVel)/All.cf_atime; // frame velocity, not fluid velocity, is what appears here
#else
    Vec3<double> v_frame = 0.5*(VelPred_j + local.Vel)/All.cf_atime; // variable to use below //
#endif
#if defined(RT_INFRARED)
    double Fluxes_Rad_E_gamma_T_weighted_IR = 0;
#endif
    double Fluxes_Rad_E_gamma[N_RT_FREQ_BINS];
    
    
#if !defined(RT_EVOLVE_FLUX) /* this means we just solve the diffusion equation for the eddington tensor, done in the loop below */
    int k_freq;
    for(k_freq=0;k_freq<N_RT_FREQ_BINS;k_freq++)
    {
        Fluxes_Rad_E_gamma[k_freq] = 0;
        double kappa_ij = 0.5 * (local.RT_DiffusionCoeff[k_freq] + rt_diffusion_coefficient(j,k_freq, CellP)); // physical
        if((kappa_ij>0)&&(local.Mass>0)&&(P[j].Mass>0))
        {
            double scalar_i = local.Rad_E_gamma[k_freq] / V_i; // volumetric photon number density in this frequency bin (1/code volume) //
            double scalar_j = CellP[j].Rad_E_gamma_Pred[k_freq] / V_j;
            
            double d_scalar = (scalar_i - scalar_j); // units (1/code volume)
            double conduction_wt = kappa_ij * All.cf_a3inv/All.cf_atime;  // weight factor and conversion to physical units
            double cmag=0., grad_norm=0, grad_dot_x_ij=0.0;
            for(k=0;k<3;k++)
            {
                /* the flux is determined by the energy density gradient */
                double grad = 0.5 * (local.Gradients.Rad_E_gamma_ET[k_freq][k] + CellP[j].Gradients.Rad_E_gamma_ET[k_freq][k]); // (1/(code volume*code length))
                double grad_direct = d_scalar * kernel.dp[k] * rinv*rinv; // (1/(code volume*code length))
                grad_dot_x_ij += grad * kernel.dp[k]; // dp = local - j
                grad = MINMOD_G( grad , grad_direct );
#if defined(GALSF) || defined(COOLING) || defined(SINK_PARTICLES)
                double grad_direct_vs_abs_fac = 2.0;
#else
                double grad_direct_vs_abs_fac = 5.0;
#endif
                if(grad*grad_direct < 0) {if(fabs(grad_direct) > grad_direct_vs_abs_fac*fabs(grad)) {grad = 0.0;}}
                cmag += Face_Area_Vec[k] * grad;
                grad_norm += grad*grad;
            }
            double A_dot_grad_alignment = cmag*cmag / (Face_Area_Norm*Face_Area_Norm * grad_norm); // dimensionless
            cmag *= -conduction_wt; // multiplies through the coefficient to get actual flux (physical) //

            /* here we add the HLL-like correction term. this greatly reduces noise and improves the stability of the diffusion.
            	however it comes at the cost of (significant) additional numerical diffusion */
            double v_eff_touse = DMIN(c_light_eff , kappa_ij / Particle_Size_j); // physical
            double c_hll = DMIN(0.5*fabs(face_vel_i-face_vel_j) + v_eff_touse , c_light_eff);
            double q = 0.5 * c_hll * kernel.r * All.cf_atime / fabs(1.e-37 + kappa_ij); q = (0.2 + q) / (0.2 + q + q*q); // physical
            double d_scalar_tmp = d_scalar - grad_dot_x_ij; // (1/code volume)
            double d_scalar_hll = MINMOD(d_scalar , d_scalar_tmp) * All.cf_a3inv; // physical
            double hll_tmp = -A_dot_grad_alignment * q * Face_Area_Norm * c_hll * d_scalar_hll; // physical
            
            /* add asymptotic-preserving correction so that numerical flux doesn't dominate in optically thick limit */
            double tau_c_j = Particle_Size_j * CellP[j].Rad_Kappa[k_freq]*CellP[j].Density*All.cf_a3inv; // = L_particle / (lambda_mean_free_path) = L*kappa*rho (physical) //
            double hll_corr = 1./(1. + 1.5*DMAX(tau_c_i[k_freq],tau_c_j));
            hll_tmp *= hll_corr;
            
            double thold_hll = 2.0*fabs(cmag);
            if(fabs(hll_tmp)>thold_hll) {hll_tmp*=thold_hll/fabs(hll_tmp);}
            double cmag_corr = cmag + hll_tmp;
            cmag = MINMOD(HLL_DIFFUSION_COMPROMISE_FACTOR*cmag, cmag_corr);
            /* flux-limiter to ensure flow is always down the local gradient */
            double f_direct = -conduction_wt * (1./9.) * Face_Area_Norm*d_scalar*rinv; // physical
            double check_for_stability_sign = f_direct*cmag;
            if((check_for_stability_sign < 0) && (fabs(f_direct) > HLL_DIFFUSION_OVERSHOOT_FACTOR*fabs(cmag))) {cmag = 0;}

            // prevent super-luminal local fluxes //
            double R_flux = fabs(cmag) / (3. * Face_Area_Norm * c_light_eff * (fabs(d_scalar)*All.cf_a3inv) + 1.e-37); // physical
            R_flux = (1. + 12.*R_flux) / (1. + 12.*R_flux*(1.+R_flux)); // 12 arbitrary but >>1 gives good behavior here //
#ifndef FREEZE_HYDRO
            cmag *= R_flux;
#endif
            
            // now we need to add the advective flux. note we do this after the limiters above, since those are designed for the diffusive terms, and this is simpler and more stable. we do this zeroth order (super-diffusive, but that's fine for our purposes)
            double cmag_adv=0, fluxlim_ij=1, v_Area_dot_rt = dot(v_frame, Face_Area_Vec), v_Fluid_dot_rt = dot(0.5*(local.Vel+VelPred_j)/All.cf_atime, Face_Area_Vec);
            double scalar_ij_phys = 2.*scalar_i*scalar_j/(scalar_i+scalar_j) * All.cf_a3inv; // use harmonic mean here, to weight lower value
#ifdef RT_FLUXLIMITER
            double fluxlim_j = CellP[j].flux_limiter(k_freq);
            double fluxlim_i = local.RT_DiffusionCoeff[k_freq] * local.Density * local.Rad_Kappa[k_freq] / c_light_eff; /* figure this out by what we've passed to save an extra variable being sent, here */
            fluxlim_ij = 0.5 * (fluxlim_i+fluxlim_j);
#endif
            double fac_fluxlim = rsol_corr*(4./3.)*fluxlim_ij*v_Fluid_dot_rt - v_Area_dot_rt; /* also need to account for where the RSOL terms appear in the asymptotic flux with an RSOL */
#ifdef RT_RADPRESSURE_IN_HYDRO
            fac_fluxlim = rsol_corr*fluxlim_ij*v_Fluid_dot_rt - v_Area_dot_rt + (2.*rt_absorb_frac_albedo(j,k_freq, P, CellP))*(fluxlim_ij/3.)*v_Fluid_dot_rt; // when P is included in hydro solver, some terms are automatically included, some not, so the pre-factor here needs to be revised
#endif
            cmag_adv += scalar_ij_phys * fac_fluxlim; // need to be careful with the sign here. since this is an oriented area and A points from j to i, need to watch the sign here (recently flipped in push - need to test). the 1/3 sometimes above owes to the fact that this is really the --pressure-- term for FLD-like methods, the energy term is implicitly part of the flux already if we're actually doing this correctly //
            cmag_adv += fabs(v_Area_dot_rt) * (scalar_j-scalar_i); // hll (rusanov) flux to stabilize and smooth flow
            if(fabs(cmag_adv)>0) // now limit the advective flux like we limit other fluxes
            {
                double cmag_max = 0.5 * DMAX(1,0.5*(tau_c_i[k_freq]+tau_c_j)) * (fabs(v_Area_dot_rt/Face_Area_Norm)/c_light_eff) * fabs(cmag); /* the 0.5 factor gives better result for the outflow test */
                if(fabs(cmag_adv) > cmag_max) {cmag_adv *= cmag_max/fabs(cmag_adv);}
                cmag += cmag_adv;
            }
            
            cmag *= dt_hydrostep; // all in physical units //
            if(fabs(cmag) > 0)
            {
                // enforce a flux limiter for stability (to prevent overshoot) //
                double thold_hll = 0.25 * DMIN(fabs(scalar_i*V_i-scalar_j*V_j),DMAX(fabs(scalar_i*V_i),fabs(scalar_j*V_j))); // physical
#ifdef RT_ENHANCED_NUMERICAL_DIFFUSION
                thold_hll *= 2.0;
#endif
                if(check_for_stability_sign<0) {thold_hll *= 1.e-2;}
                if(fabs(cmag)>thold_hll) {cmag *= thold_hll/fabs(cmag);}
                cmag /= dt_hydrostep;
                Fluxes_Rad_E_gamma[k_freq] += cmag;
#ifdef RT_INFRARED // define advected radiation temperature based on direction of net radiation flow //
                if(k_freq==RT_FREQ_BIN_INFRARED) {if(cmag > 0) {Fluxes_Rad_E_gamma_T_weighted_IR = cmag/(MIN_REAL_NUMBER+CellP[j].Radiation_Temperature);} else {Fluxes_Rad_E_gamma_T_weighted_IR = cmag/(MIN_REAL_NUMBER+local.Radiation_Temperature);}}
#endif
            } // if(conduction_wt > 0)
            
        } // close check that kappa and particle masses are positive
    }


#else /* RT_EVOLVE_FLUX is ON, so we don't solve a diffusion equation, but a system of two standard advection-like equations */


    int k_freq; double V_i_phys = V_i / All.cf_a3inv, V_j_phys = V_j / All.cf_a3inv;
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR) /* face fluxes of the flux moment: needed only if its update does not take the pressure-tensor divergence from the gradients */
    Vec3<double> Fluxes_Rad_Flux[N_RT_FREQ_BINS];
#endif
#ifdef RT_OPEN_BOX_BOUNDARY
    /* a pair whose separation wraps across a periodic face: each cell sees outside the box instead of the other cell.
       Energy leaves through the face at the outgoing half-range flux of the cell's own (E, F) and is deleted; the background
       (zero without RT_ISRF_BACKGROUND) enters at the half-range flux of an isotropic field, c u / 4. The pressure across
       the face is the cell's own. */
    double rt_edge_rate[2][2][N_RT_FREQ_BINS] = {}; /* [i or j][leaving, entering][band], energy per time */
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    Vec3<double> Fluxes_Rad_Flux_j[N_RT_FREQ_BINS];
#endif
    double rt_edge_urad[N_RT_FREQ_BINS]; {int kb; for(kb=0;kb<N_RT_FREQ_BINS;kb++) {rt_edge_urad[kb] = 0;}}
#ifdef RT_ISRF_BACKGROUND
    get_background_isrf_urad(-1, rt_edge_urad);
#endif
#if defined(RT_INFRARED)
    double Fluxes_Rad_E_gamma_T_weighted_IR_j = 0;
#endif
#endif
#ifdef RT_M1_SECONDORDER
    /* face distances for second-order reconstruction: face lies at midpoint, s_star_ij=0 */
    double dist_rt_i[3], dist_rt_j[3];
    for(k=0;k<3;k++) {dist_rt_i[k] = -0.5*kernel.dp[k]; dist_rt_j[k] = 0.5*kernel.dp[k];}
#endif
    for(k_freq=0;k_freq<N_RT_FREQ_BINS;k_freq++)
    {
        Fluxes_Rad_E_gamma[k_freq] = 0;
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
        Fluxes_Rad_Flux[k_freq] = {};
#endif
        double scalar_i = local.Rad_E_gamma[k_freq] / V_i_phys; // volumetric photon number density in this frequency bin (E_phys/L_phys^3)//
        double scalar_j = CellP[j].Rad_E_gamma_Pred[k_freq] / V_j_phys;
#ifdef RT_M1_SECONDORDER
        /* reconstruct energy density at face using gradient; grad is d(E/V_code)/dx_code, scale by cf_a3inv for physical */
        {
            MyFloat grad_E_i[3], grad_E_j[3];
            for(k=0;k<3;k++) {
                grad_E_i[k] = (MyFloat)(local.Gradients.Rad_E_gamma_Grad[k_freq][k] * All.cf_a3inv);
                grad_E_j[k] = (MyFloat)(CellP[j].Gradients.Rad_E_gamma_Grad[k_freq][k] * All.cf_a3inv);
            }
            double scalar_i_face, scalar_j_face;
            reconstruct_face_states(scalar_i, grad_E_i, scalar_j, grad_E_j, dist_rt_i, dist_rt_j, &scalar_j_face, &scalar_i_face, 1);
            scalar_i = scalar_i_face; scalar_j = scalar_j_face;
        }
#endif
#ifdef RT_OPEN_BOX_BOUNDARY
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
        Fluxes_Rad_Flux_j[k_freq] = {};
#endif
        if(rt_pair_across_box_edge)
        {
            if((local.Mass>0)&&(P[j].Mass>0)&&(dt_hydrostep>0)&&(Face_Area_Norm>0))
            {
                /* the box face this pair crosses: n_box is its outward normal seen from i (j's image lies beyond it), and the
                   pair's share of the face is the face area projected on it, so the shares of a cell's pairs add up to its
                   part of the box face even though the pair faces themselves are oblique */
                Vec3<double> n_box = {}; {int kd; for(kd=0;kd<3;kd++) {if(dp_unwrapped[kd] != kernel.dp[kd]) {n_box[kd] = (kernel.dp[kd] < 0) ? 1. : -1.;}}}
                n_box /= sqrt(n_box.norm_sq());
                double A_box = DMAX(0., -dot(Face_Area_Vec, n_box)); /* Face_Area_Vec points from j to i */
                double s_c[2] = {scalar_i, scalar_j}, v_c[2] = {V_i_phys, V_j_phys};
                double fn_c[2] = {dot(local.Rad_Flux[k_freq], n_box) / V_i_phys, -dot(CellP[j].Rad_Flux_Pred[k_freq], n_box) / V_j_phys};
                int m; for(m=0;m<2;m++)
                {
                    /* outgoing half-range flux through the box face: F.n for a beamed field, c e/4 + F.n/2 (Marshak) for a diffuse one */
                    double f_out = DMAX(0., DMAX(fn_c[m], 0.25*c_light_eff*s_c[m] + 0.5*fn_c[m]));
                    if(A_box > 0) {f_out = DMIN(f_out, 0.5*s_c[m]*v_c[m] / (A_box*dt_hydrostep));} /* as the interior limiter: at most half the cell per step */
                    rt_edge_rate[m][0][k_freq] = -A_box * f_out;
                    rt_edge_rate[m][1][k_freq] = A_box * 0.25 * c_light_eff * rt_edge_urad[k_freq];
                }
                Fluxes_Rad_E_gamma[k_freq] = rt_edge_rate[0][0][k_freq] + rt_edge_rate[0][1][k_freq];
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                Fluxes_Rad_Flux[k_freq] = (c_light_eff*c_light_eff*scalar_i/3.) * Face_Area_Vec;
                Fluxes_Rad_Flux_j[k_freq] = (-c_light_eff*c_light_eff*scalar_j/3.) * Face_Area_Vec;
#endif
#ifdef RT_INFRARED
                if(k_freq==RT_FREQ_BIN_INFRARED) {
                    double T_bg = MIN_REAL_NUMBER;
#ifdef RT_ISRF_BACKGROUND
                    T_bg = background_isrf_cmb_Teff();
#endif
                    Fluxes_Rad_E_gamma_T_weighted_IR = rt_edge_rate[0][0][k_freq]/(MIN_REAL_NUMBER+local.Radiation_Temperature) + rt_edge_rate[0][1][k_freq]/(MIN_REAL_NUMBER+T_bg);
                    Fluxes_Rad_E_gamma_T_weighted_IR_j = rt_edge_rate[1][0][k_freq]/(MIN_REAL_NUMBER+CellP[j].Radiation_Temperature) + rt_edge_rate[1][1][k_freq]/(MIN_REAL_NUMBER+T_bg);
                }
#endif
            }
            continue;
        }
#endif
        if((scalar_i+scalar_j>0)&&(local.Mass>0)&&(P[j].Mass>0)&&(dt_hydrostep>0)&&(Face_Area_Norm>0))
        {
            double d_scalar = scalar_i - scalar_j;
            double cmag=0., thold_hll;
            Vec3<double> flux_i = local.Rad_Flux[k_freq]/V_i_phys - rsol_corr*v_frame*scalar_i, flux_j = CellP[j].Rad_Flux_Pred[k_freq]/V_j_phys - rsol_corr*v_frame*scalar_j; // units (E_phys/[t_phys*L_phys^2]) [physical]. include advective flux terms here
            double kappa_i = local.RT_DiffusionCoeff[k_freq], kappa_j = rt_diffusion_coefficient(j,k_freq, CellP), kappa_ij = 0.5*(kappa_i+kappa_j); // physical units

            /* calculate the eigenvalues for the HLLE flux-weighting */
#ifdef RT_M1_SECONDORDER
            /* with second-order reconstruction, recompute flux_i, flux_j per-component at the face */
            double grad_norm = 0, face_dot_flux = 0;
            for(k=0;k<3;k++)
            {
                double flux_i_raw = local.Rad_Flux[k_freq][k]/V_i_phys;
                double flux_j_raw = CellP[j].Rad_Flux_Pred[k_freq][k]/V_j_phys;
                /* reconstruct each flux component at the face; grad is d(F_k/V_code)/dx_code, scale by cf_a3inv */
                {
                    MyFloat grad_F_i[3], grad_F_j[3];
                    int k3; for(k3=0;k3<3;k3++) {
                        grad_F_i[k3] = (MyFloat)(local.Gradients.Rad_Flux_Grad[k_freq][k][k3] * All.cf_a3inv);
                        grad_F_j[k3] = (MyFloat)(CellP[j].Gradients.Rad_Flux_Grad[k_freq][k][k3] * All.cf_a3inv);
                    }
                    double flux_i_face, flux_j_face;
                    reconstruct_face_states(flux_i_raw, grad_F_i, flux_j_raw, grad_F_j, dist_rt_i, dist_rt_j, &flux_j_face, &flux_i_face, 1);
                    flux_i_raw = flux_i_face; flux_j_raw = flux_j_face;
                }
                flux_i[k] = flux_i_raw - rsol_corr*v_frame[k]*scalar_i;
                flux_j[k] = flux_j_raw - rsol_corr*v_frame[k]*scalar_j; // units (E_phys/[t_phys*L_phys^2]) [physical]. include advective flux terms here
                double grad = 0.5*(flux_i[k] + flux_j[k]);
                grad_norm += grad*grad;
                face_dot_flux += Face_Area_Vec[k] * grad; /* remember, our 'flux' variable is a volume-integral */
            }
            grad_norm = sqrt(grad_norm) + MIN_REAL_NUMBER;
#else
            Vec3<double> grad_vec = 0.5*(flux_i + flux_j);
            double grad_norm = sqrt(grad_vec.norm_sq()) + MIN_REAL_NUMBER;
            double face_dot_flux = dot(Face_Area_Vec, grad_vec); /* remember, our 'flux' variable is a volume-integral */
#endif
            double cos_theta_face_flux = face_dot_flux / (Face_Area_Norm * grad_norm); // angle between flux and face vector normal
            if(cos_theta_face_flux < -1) {cos_theta_face_flux=-1;} else {if(cos_theta_face_flux > 1) {cos_theta_face_flux=1;}}
            double hlle_wtfac_u=0.5, hlle_wtfac_f=0.5; // this corresponds to the Global-Lax-Friedrichs (GLF) flux function
            /* the flux is already known (its explicitly evolved, rather than determined by the gradient of the energy density */
            cmag = dot(Face_Area_Vec, hlle_wtfac_f*flux_i + (1.-hlle_wtfac_f)*flux_j); /* remember, our 'flux' variable is a volume-integral [all physical units here] */

#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
            /* now compute the 'flux source term' - divergence of the radiation pressure tensor */
            Vec3<double> cmag_flux = {};
            Vec3<double> ET_dot_Face_i = local.ET[k_freq].matvec(Face_Area_Vec); /* compute face dotted into eddington tensors for both sides */
            Vec3<double> ET_dot_Face_j = CellP[j].ET[k_freq].matvec(Face_Area_Vec);
#ifdef RT_ENHANCED_NUMERICAL_DIFFUSION
            cmag_flux += (c_light_eff*c_light_eff * 0.5*(scalar_i + scalar_j)/3.) * Face_Area_Vec;
#else
            for(k=0;k<3;k++) {cmag_flux[k] += c_light_eff*c_light_eff * (hlle_wtfac_f*scalar_i*ET_dot_Face_i[k] + (1.-hlle_wtfac_f)*scalar_j*ET_dot_Face_j[k]);}
#endif
#endif
            
            /* add asymptotic-preserving correction so that numerical flux doesn't unphysically dominate in optically thick limit */
            double v_eff_touse = DMIN(c_light_eff , kappa_ij / Particle_Size_j); // physical
            double c_hll = DMIN( 0.5*fabs(face_vel_i-face_vel_j) + DMAX(1.,hlle_wtfac_u) * v_eff_touse , c_light_eff ); // physical
            double tau_c_j = Particle_Size_j * CellP[j].Rad_Kappa[k_freq]*(CellP[j].Density*All.cf_a3inv); // = L_particle / (lambda_mean_free_path) = L*kappa*rho [physical units] //
            double hll_corr = 1./(1. + 1.5*DMAX(tau_c_i[k_freq],tau_c_j));
            /* q below is a limiter to try and make sure the diffusion speed given by the hll flux doesn't exceed the diffusion speed in the diffusion limit */
            double q = 0.5 * c_hll * (kernel.r*All.cf_atime) / fabs(MIN_REAL_NUMBER + kappa_ij); q = (0.2 + q) / (0.2 + q + q*q); // physical
            double renormerFAC = DMIN(1.,fabs(cos_theta_face_flux*cos_theta_face_flux * q * hll_corr));            
#ifdef RT_ENHANCED_NUMERICAL_DIFFUSION
            renormerFAC = 1;
#endif
#if !defined(RT_ENHANCED_NUMERICAL_DIFFUSION)
            double RTopticaldepth = DMIN(Particle_Size_i,Particle_Size_j) * c_light_eff / kappa_ij;
            double reductionfactor = sqrt((1.0-exp(-RTopticaldepth*RTopticaldepth))) / RTopticaldepth;
            double reducedcM1 = reductionfactor * c_light_eff / sqrt(3.0);
            v_eff_touse = DMAX(reducedcM1 , 2.*kernel.vsig);
            c_hll = DMIN( 0.5*fabs(face_vel_i-face_vel_j) + v_eff_touse , c_light_eff );
            hll_corr = 1. / (1. + 1.5 * v_eff_touse * DMAX(Particle_Size_j/kappa_j , Particle_Size_i/kappa_i));
            q = 0.5 * c_hll * (kernel.r * All.cf_atime) / fabs(MIN_REAL_NUMBER + kappa_ij); q = (0.2 + q) / (0.2 + q + q*q);
            renormerFAC = DMIN(1.,fabs(cos_theta_face_flux*cos_theta_face_flux * q * hll_corr));

#ifndef RT_M1_SECONDORDER /* with RT_M1_SECONDORDER, scalar_i/j are already face-reconstructed so this correction is redundant */
            double scalar_jr=scalar_j, scalar_ir=scalar_i, d_scalar_hll=d_scalar, d_scalar_ij=0;
            scalar_jr += 0.5*dot(kernel.dp, local.Gradients.Rad_E_gamma_ET[k_freq])*All.cf_a3inv; scalar_ir -= 0.5*dot(kernel.dp, CellP[j].Gradients.Rad_E_gamma_ET[k_freq])*All.cf_a3inv;
            d_scalar_ij=scalar_ir-scalar_jr; if((d_scalar_ij*d_scalar>0)&&(fabs(d_scalar_ij)<fabs(d_scalar))) {d_scalar_hll=d_scalar_ij;}
            d_scalar = d_scalar_hll;
#endif
#endif

            /* flux-limiter to ensure flow is always down the local gradient [no 'uphill' flow] */
            double f_direct = -Face_Area_Norm * c_hll * d_scalar * renormerFAC; // simple HLL term for frame moving at 1/2 inter-particle velocity: here not limited [physical units] //
            if(dt_hydrostep>0) {
                double f_direct_max = 0.25 * fabs(d_scalar) * DMIN(V_i_phys , V_j_phys) / dt_hydrostep;
                if(fabs(f_direct) > f_direct_max) {f_direct *= f_direct_max / fabs(f_direct);}} else {f_direct=0;}
            double sign_c0 = f_direct*cmag;
            if((sign_c0 < 0) && (fabs(f_direct) > fabs(cmag))) {cmag = 0;}
#ifdef RT_ENHANCED_NUMERICAL_DIFFUSION
            if(cmag != 0)
#endif
            {
                if(f_direct != 0)
                {
                    thold_hll = (0.5*hlle_wtfac_u) * fabs(cmag); // add hll term but flux-limited //
//#ifndef RT_ENHANCED_NUMERICAL_DIFFUSION
                    if(fabs(f_direct) > thold_hll) {f_direct *= thold_hll/fabs(f_direct);}
//#endif
                    cmag += f_direct;
                }
                // enforce a flux limiter for stability (to prevent overshoot) //
                cmag *= dt_hydrostep; // all in physical units //
                double sVi = scalar_i*V_i_phys, sVj = scalar_j*V_j_phys; // physical units //
                thold_hll = 0.25 * DMAX(fabs(sVi-sVj), DMAX(fabs(sVi), fabs(sVj)));
#ifdef RT_ENHANCED_NUMERICAL_DIFFUSION
                thold_hll *= 2.0; // allow this term to be more generous //
#ifdef SINK_WIND_SPAWN // 
                if(local.ConditionNumber < 0 || P[j].ID == All.SpawnedWindCellID) {thold_hll *= 0.25;}  // be extra conservative if dealing with fluxes involving jet cells - won't be particularly accurate anyway
#endif
#endif

//#ifndef RT_ENHANCED_NUMERICAL_DIFFUSION
                if(sign_c0 < 0) {thold_hll *= 1.e-2;} // if opposing signs, restrict this term //
//#endif
                /* with opposite signs the transfer runs up the gradient, out of the cell with the lower energy density, which the bound
                   above (set by the larger energy of the two) does not protect: also limit it to a quarter of the donor's energy */
                if(sign_c0 < 0) {double e_donor = (cmag > 0) ? CellP[j].Rad_E_gamma_Pred[k_freq] : local.Rad_E_gamma[k_freq]; thold_hll = DMIN(thold_hll, 0.25*DMAX(e_donor, 0.));}
                if(fabs(cmag)>thold_hll) {cmag *= thold_hll/fabs(cmag);}
                cmag /= dt_hydrostep;
                Fluxes_Rad_E_gamma[k_freq] += cmag; // returned in physical units //
#ifdef RT_INFRARED // define advected radiation temperature based on direction of net radiation flow //
                if(k_freq==RT_FREQ_BIN_INFRARED) {if(cmag > 0) {Fluxes_Rad_E_gamma_T_weighted_IR = cmag/(MIN_REAL_NUMBER+CellP[j].Radiation_Temperature);} else {Fluxes_Rad_E_gamma_T_weighted_IR = cmag/(MIN_REAL_NUMBER+local.Radiation_Temperature);}}
#endif
            } // cmag != 0
            
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
            /* alright, now we calculate and limit the HLL diffusive fluxes for the radiative fluxes */
            double hll_mult_dmin = 1;
            for(k=0;k<3;k++)
            {
                // going to 0.5 instead of 1 here strongly increases diffusion: still get squared HII region, but very bad shadowing
                double f_direct = -Face_Area_Norm * c_hll * (flux_i[k]-flux_j[k]); // * renormerFAC; [all physical units]
                if(f_direct != 0)
                {
                    thold_hll = 1.0 * fabs(cmag_flux[k]) / fabs(f_direct); // coefficient of 0.5-1: 0.5=longer-lasting shadows, more 'memory' effect/shape distortion of HII regions; 1=fill in shadows faster, less HII distortion
                    if(thold_hll < hll_mult_dmin) {hll_mult_dmin = thold_hll;}
                }
            }
                        
            // now we need to add the advective flux. note we do this after the limiters above, since those are designed for the diffusive terms, and this is simpler and more stable. we do this zeroth order (super-diffusive, but that's fine for our purposes)
            double flux_dot_face = dot(0.5*(flux_i+flux_j), Face_Area_Vec), v_Area_dot_rt = rsol_corr*dot(v_frame, Face_Area_Vec); // order of operations needs care here. following through on the divergence theorem carefully, the transport follows v, with A dotted into flux here, rather than A.v or some other law
            //for(k=0;k<3;k++) {cmag_flux[k] += -v_frame[k]*flux_dot_face + 0.5*fabs(v_Area_dot_rt)*(flux_j[k]-flux_i[k]);} // need to be careful with the sign here. since this is an oriented area and A points from j to i, need to flip the sign here //
            cmag_flux += -v_Area_dot_rt*0.5*(flux_i+flux_j) + (0.5*fabs(v_Area_dot_rt))*(flux_j-flux_i); // need to be careful with the sign here. since this is an oriented area and A points from j to i, need to flip the sign here //

            for(k=0;k<3;k++)
            {
                double f_direct = -Face_Area_Norm * c_hll * (flux_i[k] - flux_j[k]); // [physical units]
                double sign_agreement = f_direct * cmag_flux[k];
                if((sign_agreement < 0) && (fabs(f_direct) > fabs(cmag_flux[k]))) {cmag_flux[k] = 0;}
                if(cmag_flux[k] != 0)
                {
                    cmag_flux[k] += hll_mult_dmin * f_direct; // add diffusive flux //
                    /* flux-limiter to prevent overshoot */
                    cmag_flux[k] *= dt_hydrostep;
                    thold_hll = DMIN( DMAX( DMIN(fabs(local.Rad_Flux[k_freq][k]), fabs(CellP[j].Rad_Flux_Pred[k_freq][k])) , fabs(local.Rad_Flux[k_freq][k]-CellP[j].Rad_Flux_Pred[k_freq][k]) ) , DMAX(fabs(local.Rad_Flux[k_freq][k]), fabs(CellP[j].Rad_Flux_Pred[k_freq][k])) );
                    double fii=V_i_phys*scalar_i*c_light_eff, fjj=V_j_phys*scalar_j*c_light_eff; // physical units //
                    double tij = DMIN( DMAX( DMIN(fabs(fii),fabs(fjj)) , fabs(fii-fjj) ) , DMAX(fabs(fii),fabs(fjj)) );
                    thold_hll = 0.25 * DMAX( thold_hll , 0.5*tij );
                    if(fabs(cmag_flux[k])>thold_hll) {cmag_flux[k] *= thold_hll/fabs(cmag_flux[k]);}
                    Fluxes_Rad_Flux[k_freq][k] += cmag_flux[k] / dt_hydrostep; // all returned in physical units
                }
            }
#endif
        } // close check that energy and masses are positive
    }

#endif
    
    // assign the actual fluxes //
#ifdef RT_OPEN_BOX_BOUNDARY
    if(rt_pair_across_box_edge) /* each side keeps its own exchange with outside the box: nothing passes between i and j */
    {
        /* each cell's exchange with outside is evaluated once per step of that cell (by itself, or by the partner that evaluates
           the pair for both); with RT_CONSERVATIVE_EXCHANGE it is booked as energy over that step and applied by the kicks as the
           pair exchanges are, and the rates are used by the drift only */
        int m;
        for(k=0;k<N_RT_FREQ_BINS;k++) {
            out.Dt_Rad_E_gamma[k] += FluxCorrectionFactor_to_i * Fluxes_Rad_E_gamma[k];
#ifdef RT_CONSERVATIVE_EXCHANGE
            out.Dt_Rad_E_gamma_Exch[k] += FluxCorrectionFactor_to_i * Fluxes_Rad_E_gamma[k];
            for(m=0;m<2;m++) {double dE = FluxCorrectionFactor_to_i * rt_edge_rate[0][m][k] * dt_hydrostep_i; out.dRad_E_gamma_Edge[m][k] += dE; out.dRad_E_gamma_Edge_Open[m][k] += RT_EXCHANGE_OPEN_FRAC * dE;}
#else
            for(m=0;m<2;m++) {out.Dt_Rad_E_gamma_Edge[m][k] += FluxCorrectionFactor_to_i * rt_edge_rate[0][m][k];}
#endif
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
            out.Dt_Rad_Flux[k] += FluxCorrectionFactor_to_i * Fluxes_Rad_Flux[k];
#endif
        }
#if defined(RT_INFRARED)
        out.Dt_Rad_E_gamma_T_weighted_IR += FluxCorrectionFactor_to_i * Fluxes_Rad_E_gamma_T_weighted_IR;
#ifdef RT_CONSERVATIVE_EXCHANGE
        out.Dt_Rad_E_gamma_T_weighted_IR_Exch += FluxCorrectionFactor_to_i * Fluxes_Rad_E_gamma_T_weighted_IR;
        {double dT = FluxCorrectionFactor_to_i * Fluxes_Rad_E_gamma_T_weighted_IR * dt_hydrostep_i; out.dRad_E_gamma_T_weighted_IR_Exch += dT; out.dRad_E_gamma_T_weighted_IR_Exch_Open += RT_EXCHANGE_OPEN_FRAC * dT;}
#endif
        out.Dt_Rad_E_gamma_IR_inflow += FluxCorrectionFactor_to_i * rt_edge_rate[0][1][RT_FREQ_BIN_INFRARED]; /* the background's inflow and its temperature */
        if(rt_edge_rate[0][1][RT_FREQ_BIN_INFRARED] > 0) {out.Dt_Rad_E_gamma_T_weighted_IR_inflow += FluxCorrectionFactor_to_i * (Fluxes_Rad_E_gamma_T_weighted_IR - rt_edge_rate[0][0][RT_FREQ_BIN_INFRARED]/(MIN_REAL_NUMBER+local.Radiation_Temperature));}
#endif
        if(j_is_active_for_fluxes) /* HYDRO_PAIR_ONCE, pure MPI only: j's own exchange with outside, written directly as j's rates are */
        {
            for(k=0;k<N_RT_FREQ_BINS;k++) {
                double rate_j = FluxCorrectionFactor_to_j * (rt_edge_rate[1][0][k] + rt_edge_rate[1][1][k]);
                CellP[j].Dt_Rad_E_gamma[k] += rate_j;
#ifdef RT_CONSERVATIVE_EXCHANGE
                CellP[j].Dt_Rad_E_gamma_Exch[k] += rate_j;
                for(m=0;m<2;m++)
                {
                    double dE = FluxCorrectionFactor_to_j * rt_edge_rate[1][m][k] * dt_hydrostep_j;
                    CellP[j].dRad_E_gamma_Edge[m][k] += dE; CellP[j].dRad_E_gamma_Edge_Open[m][k] += 0.5 * dE;
                }
#else
                for(m=0;m<2;m++) {CellP[j].Dt_Rad_E_gamma_Edge[m][k] += FluxCorrectionFactor_to_j * rt_edge_rate[1][m][k];}
#endif
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                CellP[j].Dt_Rad_Flux[k] += FluxCorrectionFactor_to_j * Fluxes_Rad_Flux_j[k];
#endif
            }
#if defined(RT_INFRARED)
            CellP[j].Dt_Rad_E_gamma_T_weighted_IR += FluxCorrectionFactor_to_j * Fluxes_Rad_E_gamma_T_weighted_IR_j;
#ifdef RT_CONSERVATIVE_EXCHANGE
            CellP[j].Dt_Rad_E_gamma_T_weighted_IR_Exch += FluxCorrectionFactor_to_j * Fluxes_Rad_E_gamma_T_weighted_IR_j;
            {
                double dT = FluxCorrectionFactor_to_j * Fluxes_Rad_E_gamma_T_weighted_IR_j * dt_hydrostep_j;
                CellP[j].dRad_E_gamma_T_weighted_IR_Exch += dT; CellP[j].dRad_E_gamma_T_weighted_IR_Exch_Open += 0.5 * dT;
            }
#endif
            CellP[j].Dt_Rad_E_gamma_IR_inflow += FluxCorrectionFactor_to_j * rt_edge_rate[1][1][RT_FREQ_BIN_INFRARED];
            if(rt_edge_rate[1][1][RT_FREQ_BIN_INFRARED] > 0) {CellP[j].Dt_Rad_E_gamma_T_weighted_IR_inflow += FluxCorrectionFactor_to_j * (Fluxes_Rad_E_gamma_T_weighted_IR_j - rt_edge_rate[1][0][RT_FREQ_BIN_INFRARED]/(MIN_REAL_NUMBER+CellP[j].Radiation_Temperature));}
#endif
        }
    } else {
#endif
#ifdef RT_CONSERVATIVE_EXCHANGE
    /* the cell on the shorter step evaluates the pair at each of its steps, the other only at its own syncs, so rates applied by
       each over its own step do not add to zero. The exchange over the shorter step is booked as energy for both cells (half by
       each side when both evaluate the pair on equal steps); the kicks apply it, half at the closing and half at the opening
       half-kick of this sync for cells active now, the rest at the next kick. The rates below are used by the drift only. */
    {
        double wt_exch = 0;
        if(dt_hydrostep_i < dt_hydrostep_j) {wt_exch = 1;} else {if(dt_hydrostep_i == dt_hydrostep_j) {wt_exch = j_is_active_for_fluxes ? 1 : 0.5;}}
        double booked_j[RT_EXCHANGE_NBOOK] = {0};
        for(k=0;k<N_RT_FREQ_BINS;k++)
        {
            out.Dt_Rad_E_gamma_Exch[k] += FluxCorrectionFactor_to_i * Fluxes_Rad_E_gamma[k];
            if(j_is_active_for_fluxes) {CellP[j].Dt_Rad_E_gamma_Exch[k] -= FluxCorrectionFactor_to_j * Fluxes_Rad_E_gamma[k];}
            if(wt_exch > 0)
            {
                double dE = Fluxes_Rad_E_gamma[k] * dt_hydrostep_i * wt_exch;
                out.dRad_E_gamma_Exch[k] += FluxCorrectionFactor_to_i * dE; out.dRad_E_gamma_Exch_Open[k] += RT_EXCHANGE_OPEN_FRAC * FluxCorrectionFactor_to_i * dE;
                booked_j[k] = FluxCorrectionFactor_to_j * dE;
            }
        }
#if defined(RT_INFRARED)
        out.Dt_Rad_E_gamma_T_weighted_IR_Exch += FluxCorrectionFactor_to_i * Fluxes_Rad_E_gamma_T_weighted_IR;
        if(j_is_active_for_fluxes) {CellP[j].Dt_Rad_E_gamma_T_weighted_IR_Exch -= FluxCorrectionFactor_to_j * Fluxes_Rad_E_gamma_T_weighted_IR;}
        if(wt_exch > 0)
        {
            double dT = Fluxes_Rad_E_gamma_T_weighted_IR * dt_hydrostep_i * wt_exch;
            out.dRad_E_gamma_T_weighted_IR_Exch += FluxCorrectionFactor_to_i * dT; out.dRad_E_gamma_T_weighted_IR_Exch_Open += RT_EXCHANGE_OPEN_FRAC * FluxCorrectionFactor_to_i * dT;
            booked_j[N_RT_FREQ_BINS] = FluxCorrectionFactor_to_j * dT;
        }
#endif
        if(wt_exch > 0) {rt_exchange_book(j, local.Pos, booked_j);} /* j's share is applied after the loop, in a fixed order */
    }
#endif
    for(k=0;k<N_RT_FREQ_BINS;k++) {out.Dt_Rad_E_gamma[k] += FluxCorrectionFactor_to_i * Fluxes_Rad_E_gamma[k];}
    if(j_is_active_for_fluxes) {for(k=0;k<N_RT_FREQ_BINS;k++) {CellP[j].Dt_Rad_E_gamma[k] -= FluxCorrectionFactor_to_j * Fluxes_Rad_E_gamma[k];}}
#if defined(RT_INFRARED)
    out.Dt_Rad_E_gamma_T_weighted_IR += FluxCorrectionFactor_to_i * Fluxes_Rad_E_gamma_T_weighted_IR;
    if(j_is_active_for_fluxes) {CellP[j].Dt_Rad_E_gamma_T_weighted_IR -= FluxCorrectionFactor_to_j * Fluxes_Rad_E_gamma_T_weighted_IR;}
    /* gross inflow, for whichever side of the face gains: bounds the temperature the receiving cell can be mixed up to */
    if(Fluxes_Rad_E_gamma[RT_FREQ_BIN_INFRARED] > 0)
    {
        out.Dt_Rad_E_gamma_IR_inflow += FluxCorrectionFactor_to_i * Fluxes_Rad_E_gamma[RT_FREQ_BIN_INFRARED];
        out.Dt_Rad_E_gamma_T_weighted_IR_inflow += FluxCorrectionFactor_to_i * Fluxes_Rad_E_gamma_T_weighted_IR;
    }
    else if(j_is_active_for_fluxes)
    {
        CellP[j].Dt_Rad_E_gamma_IR_inflow -= FluxCorrectionFactor_to_j * Fluxes_Rad_E_gamma[RT_FREQ_BIN_INFRARED];
        CellP[j].Dt_Rad_E_gamma_T_weighted_IR_inflow -= FluxCorrectionFactor_to_j * Fluxes_Rad_E_gamma_T_weighted_IR;
    }
#endif
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    for(k=0;k<N_RT_FREQ_BINS;k++) {out.Dt_Rad_Flux[k] += FluxCorrectionFactor_to_i * Fluxes_Rad_Flux[k];}
    if(j_is_active_for_fluxes) {for(k=0;k<N_RT_FREQ_BINS;k++) {CellP[j].Dt_Rad_Flux[k] -= FluxCorrectionFactor_to_j * Fluxes_Rad_Flux[k];}}
#endif
#ifdef RT_OPEN_BOX_BOUNDARY
    }
#endif
    
}
