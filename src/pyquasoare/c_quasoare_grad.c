#include "c_quasoare_grad.h"

/* Solution of dS/dt = f*(s) */

double wfun(double delta, double S) {
    double x = delta * S;
    if(x > 460.51)
        return 1e200;

    if(x < -460.51)
        return 1e-200;

    return exp(x);
}

double c_lin_expmxy(double x, double y) {
    double z = x * y;
    if(isnull(x) || isnull(y))
        return x;
    return x * (expm1(z) / z);
}

double c_grad_forward(double M, double S, double t0, double x0, double t){
    double x = NAN;
    double tau = t - t0;
    double exparg = 0.;

    if(isequal(t, t0, QUASOARE_EPS, 0.))
        return x0;

    if(isnull(S)){
        x = x0 + M * tau;
    }
    else {
        exparg = S * tau;
        if(fabs(exparg) < QUASOARE_EPS)
            x = x0 * (1 + exparg) + M * tau;
        else
            x = x0 * wfun(tau, S) + M * c_lin_expmxy(tau, S);
    }
    return x;
}


/* Primitive of 1/f*(s) */
double c_grad_inverse(double M, double S, double x0, double x){
    if(isnull(S)){
        return (x - x0) / M;
    }
    else {
        return 1. / S * log(fabs((S * x + M) / (S * x0 + M)));
    }
}

unsigned int c_grad_aggregate_fluxes(unsigned int ntimesteps,
                                     unsigned int nreservoirs,
                                     unsigned int nsubsteps,
                                     double * fluxes, double * fluxes_agg) {
    unsigned int ierr = 0;
    unsigned int nfxo = QUASOARE_GRAD_NFLUXES_OUTPUTS;
    unsigned int t, t_agg, ires, ifx, is_first, idx, idx_agg;
    unsigned int nres_times_t, nres_times_t_agg;

    for(t = 0; t < ntimesteps; t++) {
        t_agg = t / nsubsteps;
        is_first = t % nsubsteps == 0;

        nres_times_t = nreservoirs * t;
        nres_times_t_agg = nreservoirs * t_agg;

        for(ires = 0; ires < nreservoirs; ires ++ ) {
            /* Data indices */
            idx = nfxo * (nres_times_t + ires);
            idx_agg = nfxo * (nres_times_t_agg + ires);

            /* Set aggregate */
            for(ifx = 0; ifx < nfxo; ifx ++) {
                if(is_first)
                    fluxes_agg[idx_agg + ifx] = 0;

                fluxes_agg[idx_agg + ifx] += fluxes[idx + ifx] / nsubsteps;
            }
        }
    }
    return ierr;
}

unsigned int c_grad_aggregate_dfluxes(unsigned int ntimesteps,
                                      unsigned int nvariables,
                                      unsigned int nreservoirs,
                                      unsigned int nsubsteps,
                                      double * dfluxes, double * dfluxes_agg) {
    unsigned int ierr = 0;
    unsigned int nfxo = QUASOARE_GRAD_NFLUXES_OUTPUTS;
    unsigned int t, t_agg, ivar, ires, ifx, is_first, idx, idx_agg;
    unsigned int nvar_nres_times_t, nvar_nres_times_t_agg;

    for(t = 0; t < ntimesteps; t++) {
        t_agg = t / nsubsteps;
        is_first = t % nsubsteps == 0;

        nvar_nres_times_t = nvariables * nreservoirs * t;
        nvar_nres_times_t_agg = nvariables * nreservoirs * t_agg;

        for(ivar = 0; ivar < nvariables; ivar ++ ) {
            for(ires = 0; ires < nreservoirs; ires ++ ) {
                /* Data indices */
                idx = nfxo * (nvar_nres_times_t + nreservoirs * ivar + ires);
                idx_agg = nfxo * (nvar_nres_times_t_agg + nreservoirs * ivar + ires);

                /* Set aggregate */
                for(ifx = 0; ifx < nfxo; ifx ++) {
                    if(is_first)
                        dfluxes_agg[idx_agg + ifx] = 0;

                    dfluxes_agg[idx_agg + ifx] += dfluxes[idx + ifx] / nsubsteps;
                }
            }
        }
    }
    return ierr;
}


unsigned int c_grad_aggregate_fluxes_parallel(unsigned int nmodels,
                                              unsigned int ntimesteps,
                                              unsigned int nreservoirs,
                                              unsigned int nsubsteps,
                                              double * fluxes, double * fluxes_agg) {
    unsigned int ierr = 0, model;
    unsigned int nfxo = QUASOARE_GRAD_NFLUXES_OUTPUTS;
    unsigned int ntimesteps_agg = ntimesteps / nsubsteps;
    unsigned long idx_fx, idx_fx_agg;

    for(model = 0; model < nmodels; model ++){
        idx_fx_agg = model * ntimesteps_agg * nreservoirs * nfxo;
        idx_fx = idx_fx_agg * nsubsteps;
        ierr = c_grad_aggregate_fluxes(ntimesteps, nreservoirs, nsubsteps,
                                       &(fluxes[idx_fx]),
                                       &(fluxes_agg[idx_fx_agg]));
    }
    return ierr;
}


unsigned int c_grad_aggregate_dfluxes_parallel(unsigned int nmodels,
                                               unsigned int ntimesteps,
                                               unsigned int nvariables,
                                               unsigned int nreservoirs,
                                               unsigned int nsubsteps,
                                               double * dfluxes, double * dfluxes_agg) {
    unsigned int ierr = 0, model;
    unsigned int nfxo = QUASOARE_GRAD_NFLUXES_OUTPUTS;
    unsigned int ntimesteps_agg = ntimesteps / nsubsteps;
    unsigned long idx_dfx, idx_dfx_agg;

    for(model = 0; model < nmodels; model ++){
        idx_dfx_agg = model * ntimesteps_agg * nreservoirs * nvariables * nfxo;
        idx_dfx = idx_dfx_agg * nsubsteps;
        ierr = c_grad_aggregate_dfluxes(ntimesteps, nvariables, nreservoirs, nsubsteps,
                                        &(dfluxes[idx_dfx]),
                                        &(dfluxes_agg[idx_dfx_agg]));
    }
    return ierr;
}

unsigned int c_grad_vartype_id_to_specs(int nalphas, unsigned int type_id, unsigned int specs[3]) {
    unsigned int ierr = 0;
    unsigned int type_var, inp, jalpha_var;

    if(type_id == QUASOARE_GRAD_VARTYPE_CAPACITY ||
            type_id == QUASOARE_GRAD_VARTYPE_SCALING_INFLOW ||
            type_id == QUASOARE_GRAD_VARTYPE_SCALING_DEMAND ||
            type_id == QUASOARE_GRAD_VARTYPE_SCALING_DRAINAGE) {
        type_var = type_id;
        jalpha_var = 0;
    }
    else {
        /* Identify variable type */
        type_var = type_id / QUASOARE_NALPHAS_MAX;

        /* Identify interpolation band number */
        jalpha_var = type_id % QUASOARE_NALPHAS_MAX;
    }

    fprintf(stdout, "vid=%d tv=%d j=%d\n", type_id, type_var, jalpha_var);

    /* Identify input number */
    if(type_var == QUASOARE_GRAD_VARTYPE_SCALING_INFLOW ||
            type_var == QUASOARE_GRAD_VARTYPE_FLUXFUN_INFLOW ||
            type_var == QUASOARE_GRAD_VARTYPE_CAPACITY)
        inp = 0;
    else if (type_var == QUASOARE_GRAD_VARTYPE_SCALING_DEMAND ||
             type_var == QUASOARE_GRAD_VARTYPE_FLUXFUN_DEMAND)
        inp = 1;
    else if (type_var == QUASOARE_GRAD_VARTYPE_SCALING_DRAINAGE ||
             type_var == QUASOARE_GRAD_VARTYPE_FLUXFUN_DRAINAGE)
        inp = 2;
    else
        return QUASOARE_GRAD_TYPE_VAR_TOOLARGE;

    if(jalpha_var > nalphas - 1)
        return QUASOARE_GRAD_JALPHA_VAR_TOOLARGE;

    specs[0] = type_var;
    specs[1] = inp;
    specs[2] = jalpha_var;

    return ierr;
}


unsigned int c_grad_vartype_specs_to_id(unsigned int type_var, unsigned int jalpha_var) {
    return type_var * QUASOARE_NALPHAS_MAX + jalpha_var;
}

/* Integrate reservoir equation over 1 time step and compute associated fluxes
 * flux_scalings are scaling factors applied to
 * s[0] : f1 (inputs)
 * s[1] : f2 (demand)
 * The id of the variables is also matching this definition
 * id = 0 : derivative against reservoir
 * id = 1 : derivative of scaling applied to potential inflow
 * id = 2 : derivative of scaling applied to potential demand
 *
 * input_mapping : vector of nreservoirs × 6 output fluxes × nreservoirs × 2 input fluxes
 *   columns = [res1 / w(out1) w(out2) .. w(out6)] [res2 / w(out1) ..] ...
 *   rows = [res1 / (inp 1) (inp2)] [res2 / (inp1) (inp2)]
 *
 * dfluxes : vector of nvariables × 6 x nreservoirs
 * */
unsigned int c_grad_integrate(int nalphas, unsigned int nreservoirs, unsigned int nvariables,
                              unsigned int enforce_potential_inflow_pos,
                              double * alphas,
                              double timestep,
                              double gamma,
                              unsigned int *input_mapping,
                              double *input_mapping_weights,
                              double * Qstars,
                              double * dQstars_ext,
                              double * flux_scalings,
                              double * coefs_linear,
                              unsigned int current_reservoir_id,
                              unsigned int *variables_reservoir_id,
                              unsigned int *variables_type_id,
                              unsigned int *niter,
                              int *jalpha_ini,
                              double * x,
                              double * dx,
                              double * fluxes,
                              double * dfluxes) {
    unsigned int ierr = 0;
    unsigned int inp, out, dvar;
    unsigned long idx_c, idx_dq0;
    unsigned long idx_df, idx_df0;
    unsigned int nit=0, jalpha_next=0;

    unsigned int nfxi = QUASOARE_GRAD_NFLUXES_INPUTS;
    unsigned int nfxp = QUASOARE_GRAD_NFLUXES_POTENTIAL;
    unsigned int nfxo = QUASOARE_GRAD_NFLUXES_OUTPUTS;
    unsigned int nipmd = QUASOARE_GRAD_INPUT_MAPPING_LASTDIM;
    unsigned int ncoefs = QUASOARE_GRAD_NPIECEWISE_PARAMS;

    unsigned int ifxi = QUASOARE_GRAD_IFLUX_INFLOW;
    unsigned int ifxd = QUASOARE_GRAD_IFLUX_DEMAND;
    unsigned int ifxdr = QUASOARE_GRAD_IFLUX_DRAINAGE;
    unsigned int ifxb = QUASOARE_GRAD_IFLUX_BYPASS;
    unsigned int ifxs = QUASOARE_GRAD_IFLUX_SHORTFALL;
    unsigned int ifxo = QUASOARE_GRAD_IFLUX_OUTFLOW;
    unsigned int ifx_original;

    double M = 0., S = 0.;
    double term0, term1, term01, xmax;
    double fun0ij = 0., fun1ij = 0.;
    double mij = 0., sij = 0.;
    double expmb = 0.;
    double flx;
    double funval = 0.;
    double funval_prev = 0.;
    double alpha0, alpha1, alpha_ratio, dalpha;
    double alpha_min = alphas[0];
    double alpha_max = alphas[nalphas-1];

    double fun0j_vect[QUASOARE_GRAD_NFLUXES_INPUTS];
    double fun1j_vect[QUASOARE_GRAD_NFLUXES_INPUTS];

    double mj_vect[QUASOARE_GRAD_NFLUXES_INPUTS];
    double sj_vect[QUASOARE_GRAD_NFLUXES_INPUTS];

    /* Variables related to potential fluxes */
    double qi;
    /* .. extended Qstars including discharge fluxes
     *    + rescaling applied */
    double Qstars_ext[QUASOARE_GRAD_NFLUXES_INPUTS];
    double rescaled_Qstars_ext[QUASOARE_GRAD_NFLUXES_INPUTS];
    Qstars_ext[0] = Qstars[0];
    Qstars_ext[1] = Qstars[1];
    Qstars_ext[2] = - gamma / timestep;
    for(inp = 0 ; inp < nfxi; inp++)
        rescaled_Qstars_ext[inp] = flux_scalings[inp] * Qstars_ext[inp];

    /* Variables related to gradients */
    unsigned int reservoir_id, type_id;
    unsigned int type_var = 0;
    unsigned int jalpha_var = 0;
    unsigned int specs_var[3] = {0, 0, 0};
    double w, R, dR, dS, dM, tau;
    double dx_start, dx_end;
    double integ_x, integ_dx;
    double integ_fx[QUASOARE_GRAD_NFLUXES_INPUTS];
    double integ_dfx[QUASOARE_GRAD_NFLUXES_INPUTS] = {0.};

    double drescaled_Qstars_ext[QUASOARE_GRAD_NFLUXES_INPUTS];

    /* dmuij and dsij are used but never changed to other than 0 values.
     * This is a placeholder for future code to include derivatives against
     * linear approx coefficients */
    double dmuij[QUASOARE_GRAD_NFLUXES_INPUTS] = {0.};
    double dsij[QUASOARE_GRAD_NFLUXES_INPUTS] = {0.};

    double H, G;

    /* Max number of iteration
     * If s0 stays in [alpha0, alpha1], this number
     * should be <=nalphas. However we allow more iterations
     * if there is extrapolation */
    unsigned int niter_max = nalphas < 5 ? 10 : 2 * nalphas;

    /* Inialise variables */
    unsigned int extrapolating = 0;
    unsigned int extrapolating_low = 0;
    unsigned int extrapolating_high = 0;
    double x_low = 0;
    double x_high = 0;
    double t_final = timestep;
    double t_start = 0.;
    double t_end = 0.;
    double x_start = x[0];
    double x_end = x[0];

    /* Initial band */
    int jalpha_bounded;
    int jalpha = c_find_alpha(*jalpha_ini, nalphas, alphas, x_start);

    /* Check data */
    if(nalphas >= QUASOARE_NALPHAS_MAX)
        return QUASOARE_NALPHAS_TOO_LARGE;

    qi = Qstars[0];

    if(enforce_potential_inflow_pos) {
        if(qi < -QUASOARE_EPS)
            return QUASOARE_NEGATIVE_POTENTIAL_INFLOW_FLUX;

        Qstars[0] = qi < 0 ? 0. : qi;
    }

    if(gamma <= 0)
        return QUASOARE_CAPACITY_IS_NEGATIVE_OR_NULL;

    /* Time loop */
    while (t_end < t_final * (1 - QUASOARE_EPS) && nit < niter_max) {
        //fprintf(stdout, "\n\t=> quasoare iteration %d\n", nit);
        nit += 1;

        /* Extrapolation is triggered if s_start is
         * below alpha0+EPS for low and
         * above alpha1-EPS for high */
        extrapolating_low = jalpha < 0 ? 1 : 0;
        extrapolating_high = jalpha >= nalphas - 1 ? 1 : 0;
        extrapolating = extrapolating_low + extrapolating_high > 0 ? 1 : 0;

        /* Get band limits */
        jalpha_bounded = jalpha < 0 ? 0 : jalpha > nalphas - 2 ? nalphas - 2 : jalpha;
        alpha0 = alphas[jalpha_bounded];
        alpha1 = alphas[jalpha_bounded + 1];
        dalpha = alpha1 - alpha0;
        alpha_ratio = alpha0 / dalpha;

        if(extrapolating_low)
            alpha0 = -1 * INFINITY;
        else if (extrapolating_high)
            alpha1 = INFINITY;

        /* Sum coefficients accross fluxes */
        M = 0.; S = 0.;
        for(inp = 0 ; inp < nfxi; inp++) {
            /* Compute flux coefficients */
            if(extrapolating_low)
                idx_c = (nalphas - 1) * ncoefs * inp;
            else if(extrapolating_high)
                idx_c = (nalphas - 1) * ncoefs * inp + ncoefs * (nalphas - 2);
            else
                idx_c = (nalphas - 1) * ncoefs * inp + ncoefs * jalpha;

	        // function values at the boundaries of interpolation bands
	        fun0ij = coefs_linear[idx_c];        // fun(alpha0)
            fun0j_vect[inp] = fun0ij;

            fun1ij = coefs_linear[idx_c + 1];    // fun(alpha1)
            fun1j_vect[inp] = fun1ij;

            /* All flux functions are assumed positive except demand
             * which can oscillate between pos and neg */
            if((1 - extrapolating) && (inp != QUASOARE_GRAD_IFLUX_DEMAND) &&
                    (fun0ij < 0 || fun1ij < 0))
                return QUASOARE_NEGATIVE_FLUX_FUNCTION;

            sij = (fun1ij - fun0ij) / dalpha;    // Slope
            mij = (1 + alpha_ratio) * fun0ij - alpha_ratio * fun1ij;    // Intercept

            /* Store flux coefficents */
            mj_vect[inp] = mij;
            sj_vect[inp] = sij;

            /* Add coefficients to obtain approximation of reservoir equation */
            qi = rescaled_Qstars_ext[inp] / gamma;
            M += mij * qi;
            S += sij * qi;

            //fprintf(stdout, "\n\t\tInput %d: sc=%3.3e mij=%3.3e qi=%3.3e g=%3.3e M = %3.3e",
            //        inp, flux_scalings[inp], coefs_linear[idx_c],
            //        Qstars_ext[inp], gamma, M);
        }

        /* Check coefficients */
        if(isnan(M) || isnan(S))
            return QUASOARE_NAN_COEFF;

        M = fabs(M) < QUASOARE_EPS ? 0. : M;
        S = fabs(S) < QUASOARE_EPS ? 0. : S;

        /* Get derivative at beginning of time step */
        funval = M + S * x_start;

        /* Check continuity except for first iteration */
        if(nit > 1){
            if(notequal(funval_prev, funval, QUASOARE_ATOL, QUASOARE_RTOL))
                return QUASOARE_NOT_CONTINUOUS;
        }

        /* Try integrating up to the end of the time step */
        if(fabs(funval) < QUASOARE_EPS)
            x_end = x_start;
        else
            x_end = c_grad_forward(M, S, t_start, x_start, t_final);

        /* complete or move band if needed */
        if(x_end >= alpha0 && x_end <= alpha1) {
            /* .. s_end is within band => complete */
            t_end = t_final;
            jalpha_next = jalpha;
        }
        else {
            /* find next band depending if f is decreasing or non-decreasing */
            /* Increment time */
            if(extrapolating) {
                /* Ensure that x_end remains inside unsigned interpolation range */
                x_low = alpha_min + 2 * QUASOARE_EPS;
                x_high = alpha_max - 2 * QUASOARE_EPS;
                if(funval < 0 && extrapolating_high && x_end < x_high) {
                    x_end = x_high;
                    jalpha_next = nalphas-2;
                }
                else if (funval > 0 && extrapolating_low && x_end > x_low) {
                    x_end = x_low;
                    jalpha_next = 0;
                }
            }
            else {
                /* funval cannot be zero here because otherwise s_end
                 * is in [alpha0, alpha1] */
                if(funval < 0) {
                    x_end = alpha0;
                    jalpha_next = jalpha > -1 ? jalpha - 1 : -1;
                }
                else {
                    x_end = alpha1;
                    jalpha_next = jalpha >= nalphas - 2 ? nalphas - 1 : jalpha + 1;
                }
            }

            /* Increment time */
            t_end = t_start + c_grad_inverse(M, S, x_start, x_end);
            t_end = t_end < t_final && fabs(funval) > QUASOARE_EPS ? t_end : t_final;
        }

        if(!isfinite(x_end))
            return QUASOARE_STORE_LEVEL_INFINITE;

        /* Time increment variable */
        tau = t_end - t_start;

        /* Compute the integral of x(t) over the time interval
         * See c_quasoare_core.c::c_quad_fluxes_increment
         * for explanation of this code */
        xmax = fabs(x_start) < fabs(x_end) ? fabs(x_end) : fabs(x_start);
        term0 = fabs(M);
        term1 = fabs(S * xmax);
        term01 = term0 < term1 ? term1 : term0;

        if(term0 * QUASOARE_FLUX_TERM_RTOL1 > term1 || isnull(term1)
                || term01 < QUASOARE_EPS) {
            integ_x = (x_start + M * tau / 2) * tau;
        }
        else {
            expmb = c_lin_expmxy(tau, S);
            integ_x = x_start * expmb + (expmb - tau) * (M / S);
        }
        if(isnan(integ_x))
            return QUASOARE_NAN_INTEGX;

        /* Increment fluxes during the last unsigned interval */
        for(inp = 0; inp < nfxi; inp++){
            /* Potential flux including flux scaling */
            qi = rescaled_Qstars_ext[inp];

            /* Compute fi(x) integral */
            integ_fx[inp] = sj_vect[inp] * integ_x + mj_vect[inp] * tau;
            flx = qi / timestep * integ_fx[inp];

            if(isnan(flx))
                return QUASOARE_NAN_FLUX;

            if(nit == 1)
                fluxes[inp] = flx;
            else
                fluxes[inp] += flx;

            /* Careful here,
             * Flux bypass is negative because it's leaving the reservoir
             * Demand shortfall is positive if potential demand is negative
             * because the demand flux is negative (it leaves the reservoir),
             * hence the shortfall is positive (it corresponds to a flux
             * entering the reservoir).
             * */
            if(inp == ifxi || inp == ifxd) {
                if(nit == 1)
                    fluxes[inp + nfxi] = flx - qi / timestep * tau;
                else
                    fluxes[inp + nfxi] += flx - qi / timestep * tau;
            }
        }

        /* Total outflow = bypasss + drainage */
        fluxes[ifxo] = fluxes[ifxb] + fluxes[ifxdr];

        /******* Computation of sensitivities *******/

        /* Useful constants */
        w = wfun(tau, S);
        R = M / S;

        /* Loop over independent variables */
        for(dvar = 0; dvar < nvariables; dvar++) {
            //fprintf(stdout, "\t\tCompute sensitivities dvar=%d\n", dvar);
            reservoir_id = variables_reservoir_id[dvar];
            type_id = variables_type_id[dvar];

            /* Baseline index for derivative of Qstars */
            idx_dq0 = nfxi * dvar;

            /* Baseline index for flux derivatives */
            idx_df0 = nfxo * nreservoirs * dvar;

            /* Derivative of M, S against η */
            if (current_reservoir_id != reservoir_id) {
                /* -- variable belongs to a different reservoir -- */
                drescaled_Qstars_ext[0] = flux_scalings[0] * dQstars_ext[idx_dq0];
                drescaled_Qstars_ext[1] = flux_scalings[1] * dQstars_ext[idx_dq0 + 1];
                drescaled_Qstars_ext[2] = 0;

                dM = (mj_vect[0] * drescaled_Qstars_ext[0]
                      + mj_vect[1] * drescaled_Qstars_ext[1]) / gamma;

                dS = (sj_vect[0] * drescaled_Qstars_ext[0]
                      + sj_vect[1] * drescaled_Qstars_ext[1]) / gamma;

            } else {
                /* Extract variable specs from var id */
                ierr = c_grad_vartype_id_to_specs(nalphas, type_id, specs_var);
                if(ierr > 0)
                    return ierr;

                type_var = specs_var[0];
                inp = specs_var[1];
                jalpha_var = specs_var[2];

                /* -- variable belongs to the same reservoir -- */
                if (type_var == QUASOARE_GRAD_VARTYPE_CAPACITY) {
                    /* >> Gradient against capacity of the current reservoir << */
                    dM = -(rescaled_Qstars_ext[0] * mj_vect[0]
                        + rescaled_Qstars_ext[1] * mj_vect[1]) / gamma / gamma;

                    dS = -(rescaled_Qstars_ext[0] * sj_vect[0]
                        + rescaled_Qstars_ext[1] * sj_vect[1]) / gamma / gamma;

                    /* Derivative of Qstars */
                    dQstars_ext[idx_dq0] = 0.;
                    dQstars_ext[idx_dq0 + 1] = 0.;
                    /* .. dQ3* / dΓ = -η3 / Δ (don't forget rescaling!) */
                    dQstars_ext[idx_dq0 + 2] = rescaled_Qstars_ext[2] / gamma;
                }
                else if (type_var == QUASOARE_GRAD_VARTYPE_SCALING_INFLOW ||
                        type_var == QUASOARE_GRAD_VARTYPE_SCALING_DEMAND ||
                        type_var == QUASOARE_GRAD_VARTYPE_SCALING_DRAINAGE) {
                    /* >> Gradient against potentiel flux scaling << */

                    mij = mj_vect[inp];
                    sij = sj_vect[inp];

                    qi = Qstars_ext[inp];
                    dM = qi * mij / gamma;
                    dS = qi * sij / gamma;

                    /* Derivative of Qstars : all null except inp */
                    dQstars_ext[idx_dq0] = 0.;
                    dQstars_ext[idx_dq0 + 1] = 0.;
                    dQstars_ext[idx_dq0 + 2] = 0.;
                    dQstars_ext[idx_dq0 + inp] = qi;
                }
                else if (type_var == QUASOARE_GRAD_VARTYPE_FLUXFUN_INFLOW ||
                         type_var ==  QUASOARE_GRAD_VARTYPE_FLUXFUN_DEMAND ||
                         type_var ==  QUASOARE_GRAD_VARTYPE_FLUXFUN_DRAINAGE) {
                    /* >> Gradient against flux function value << */

                    /* Derivative of Qstars are null because they are
                     * indepedent of flux function values */
                    dQstars_ext[idx_dq0] = 0;
                    dQstars_ext[idx_dq0 + 1] = 0;
                    dQstars_ext[idx_dq0 + 2] = 0;

                    /* Case where jalpha_var is outside of the interval
                     * [jalpha_bounded, jalpha_bounded + 1]:
                     * In this case, the gradient is null because the output
                     * does not dependend on the flux function values at this
                     * point */
                    if(jalpha_var < jalpha_bounded || jalpha_var > jalpha_bounded + 1) {
                        dM = 0;
                        dS = 0;
                    }
                    else if(jalpha_var == jalpha_bounded) {
                        // Derivative against fun0ij

                        // Remember :
                        //sij = (fun1ij - fun0ij) / dalpha;    // Slope
                        //mij = (1 + alpha_ratio) * fun0ij - alpha_ratio * fun1ij;    // Intercept
                        // Mj = (Q*1 * mu1j + Q*2 * mu2j) / Γ - mu3j / Δ
                        // Sj = (Q*1 * sig1j + Q*2 * sig2j) / Γ - sig3j / Δ

                        qi = rescaled_Qstars_ext[inp];
                        dM = qi * (1 + alpha_ratio) / gamma;
                        dS = - qi / dalpha / gamma;
                    }
                    else if(jalpha_var == jalpha_bounded + 1) {
                        // Derivative against fun1ij
                        qi = rescaled_Qstars_ext[inp];
                        dM = - qi * alpha_ratio / gamma;
                        dS = qi / dalpha / gamma;
                    }
                }
                else
                    return QUASOARE_GRAD_TYPEID_NOT_FOUND;

                /* dQstars_ext already contains rescaled derivatives */
                for(inp = 0; inp < nfxi; inp++)
                    drescaled_Qstars_ext[inp] = dQstars_ext[idx_dq0 + inp];
            }

            /* Initialise dx */
            dx_start = dx[dvar];

            /* --- computation of ξ, integral of ξ, and integral of df(x)/dη ---
             * This is computed even if x is constant because ξ can still vary
             * */
            if(notnull(S)) {
                /* Compute dR and then dx_end andand integ_dx assuming S ≠ 0 */
                dR = (dM - R * dS) / S;
                dx_end = w * dx_start + dR * (w - 1.) + (x_start + R) * tau * dS * w;
                integ_dx = (dx_end - dx_start - dM * tau - dS * integ_x) / S;

            } else {
                /* Compute dx_end and integ_dx assuming S=0 */
                dx_end = dx_start + dM * tau;
                integ_dx = dx_start * tau + dM * tau * tau / 2;
            }

            for(inp = 0; inp < nfxi; inp++)
                integ_dfx[inp] = dmuij[inp] * tau + dsij[inp] * integ_x
                    + sj_vect[inp] * integ_dx;

            if(!isfinite(dx_end))
                return QUASOARE_GRAD_IS_INFINITE;

            if(isnan(dx_end))
                return QUASOARE_GRAD_IS_NAN;

            /* Compute the two terms G and H related to flux derivatives */
            for(out = 0; out < nfxo ; out++) {

                if(out < nfxi) {
                    /* Inflow, demand and drainage fluxes */
                    G = drescaled_Qstars_ext[out] / timestep * integ_fx[out];
                    H = rescaled_Qstars_ext[out] * integ_dfx[out] / timestep;

                } else if (out == ifxb || out == ifxs) {
                    /* Bypass and demand shortfall */
                    ifx_original = out == ifxb ? ifxi : ifxd;
                    G = drescaled_Qstars_ext[ifx_original]
                        * (integ_fx[ifx_original] - tau) / timestep;
                    H = rescaled_Qstars_ext[ifx_original] * integ_dfx[ifx_original] / timestep;

                } else if (out == ifxo) {
                    /* Total outflow  = drainage + bypass*/
                    G = (drescaled_Qstars_ext[ifxdr] * integ_fx[ifxdr]
                        + drescaled_Qstars_ext[ifxi] * (integ_fx[ifxi] - tau))/ timestep;
                    H = (rescaled_Qstars_ext[ifxdr] * integ_dfx[ifxdr]
                        + rescaled_Qstars_ext[ifxi] * integ_dfx[ifxi]) / timestep;
                }

                /* Final storage of flux derivative for the current reservoir */
                idx_df = idx_df0 + nfxo  * current_reservoir_id + out;

                /* Initialse dflux for the first iteration */
                if(nit == 1)
                    dfluxes[idx_df] = G + H;
                else
                    dfluxes[idx_df] += G + H;
            }

            /* Store loop variables */
            dx[dvar] = dx_end;
        }

        /* Loop for next band */
        funval_prev = M + S * x_end;

        if(isnull(funval_prev)) {
            /* .. f is null => we have reached steady state => complete */
            t_end = t_final;
            jalpha_next = jalpha;
        }
        else {
            t_start = t_end;
            x_start = x_end;
            jalpha = jalpha_next;
        }
    }

    /* Store results */
    *x = x_end;
    *niter = nit;
    *jalpha_ini = jalpha;

    /* Convergence problem */
    if(notequal(t_final, t_end, QUASOARE_ATOL, QUASOARE_RTOL) && fabs(funval)>QUASOARE_EPS)
        return QUASOARE_NO_CONVERGENCE;

    return ierr;
}


unsigned int c_grad_reservoir(int nalphas, unsigned int nval,
                     unsigned int errors,
                     unsigned int enforce_potential_inflow_pos,
                     unsigned int full_gradient,
                     double * alphas,
                     double timestep,
                     double gamma,
                     double * flux_scalings,
                     double x0,
                     double * Qstars,
                     double * coefs_linear,
                     unsigned int * niter,
                     double * x,
                     double * dx,
                     double * fluxes,
                     double * dfluxes) {
    unsigned int ierr, i, t, dvar;
    unsigned long idx_dx, idx_f, idx_df;

    unsigned int nfxi = QUASOARE_GRAD_NFLUXES_INPUTS;
    unsigned int nfxp = QUASOARE_GRAD_NFLUXES_POTENTIAL;
    unsigned int nfxo = QUASOARE_GRAD_NFLUXES_OUTPUTS;

    if(nalphas > QUASOARE_NALPHAS_MAX_RESERVOIR)
        return QUASOARE_NALPHAS_TOO_LARGE;

    /* configure model for a single reservoir */
    unsigned int current_reservoir_id = 0;

    /* .. only one reservoir with no input mapping from others */
    unsigned int nreservoirs = 1;
    unsigned int input_mapping[QUASOARE_GRAD_INPUT_MAPPING_LASTDIM] = {QUASOARE_GRAD_INPUT_MAPPING_MISSINGRESERVOIRID};
    double input_mapping_weights[1] = {0.};

    /* .. we assume that we compute the derivative
     * agains all possible variable types */
    unsigned int variables_reservoir_id[QUASOARE_GRAD_RESERVOIR_NVARS_MAX];
    unsigned int variables_type_id[QUASOARE_GRAD_RESERVOIR_NVARS_MAX];
    unsigned int type_var = 0, jalpha_var = 0, dvar_fx;
    unsigned int nvariables = 4;
    if(full_gradient)
        nvariables += nalphas * 3;

    double dQstars_ext[QUASOARE_GRAD_RESERVOIR_NVARS_MAX * QUASOARE_GRAD_NFLUXES_INPUTS];

    /* initialise derivatives of state and inputs */
    int jalpha_ini[1];
    *jalpha_ini = (int)(nalphas * (x0 - alphas[0]) / (alphas[nalphas - 1] - alphas[0]));
    x[0] = x0;

    for(dvar = 0; dvar < nvariables; dvar++){
        variables_reservoir_id[dvar] = 0;
        if(dvar <= QUASOARE_GRAD_VARTYPE_SCALING_DRAINAGE)
            variables_type_id[dvar] = dvar;
        else {
            /* Encode the variable type using the flux function index
             * and interpolation band index */
            dvar_fx = dvar - QUASOARE_GRAD_VARTYPE_SCALING_DRAINAGE - 1;
            type_var = QUASOARE_GRAD_VARTYPE_FLUXFUN_INFLOW + dvar_fx / nalphas;
            jalpha_var = dvar_fx % nalphas;
            variables_type_id[dvar] = c_grad_vartype_specs_to_id(type_var, jalpha_var);
        }

        dx[dvar] = 0.;
    }

    /* Time loop */
    for(t = 0; t < nval; t++) {
        /* indexes */
        idx_dx = nvariables * t;
        idx_f = nfxo * t;
        idx_df = nvariables * idx_f; // nvar × nfx_out × t

        /* Integrate ode */
        ierr = c_grad_integrate(nalphas, nreservoirs, nvariables,
                                enforce_potential_inflow_pos,
                                alphas, timestep,
                                gamma,
                                input_mapping,
                                input_mapping_weights,
                                &(Qstars[nfxp * t]),
                                dQstars_ext,
                                flux_scalings,
                                coefs_linear,
                                current_reservoir_id,
                                variables_reservoir_id,
                                variables_type_id,
                                &(niter[t]),
                                jalpha_ini,
                                &(x[t]),
                                &(dx[idx_dx]),
                                &(fluxes[idx_f]),
                                &(dfluxes[idx_df]));

        /* Manage errors */
        if(ierr > 0) {
            niter[t] = -1;

            for(i = 0; i < nfxo; i++)
                fluxes[idx_f + i] = NAN;

            for(dvar = 0; dvar < nvariables; dvar++)
                dx[idx_dx + dvar] = NAN;

            if(errors == 1)
                return ierr;
        }

        /* Loop states and diff states */
        if(t < nval - 1) {
            x[t + 1] = x[t];

            for(dvar = 0; dvar < nvariables; dvar ++)
                dx[idx_dx + nvariables + dvar] = dx[idx_dx + dvar];
        }
    }

    return 0;
}


unsigned int c_grad_model(int nalphas, unsigned int nreservoirs, unsigned int nvariables, unsigned int nval,
                 unsigned int errors,
                 unsigned int enforce_potential_inflow_pos,
                 double * alphas,
                 double timestep,
                 double * gammas,
                 unsigned int *input_mapping,
                 double *input_mapping_weights,
                 double * flux_scalings,
                 double * x0,
                 unsigned int *variables_reservoir_id,
                 unsigned int *variables_type_id,
                 double *Qstars,
                 double *dQstars_ext,
                 double *coefs_linear,
                 double *x,
                 double *dx,
                 double *fluxes,
                 double *dfluxes) {

    unsigned int ierr, t, dvar, inp, out, res;
    unsigned long idx_q, idx_c, idx_x, idx_xn, idx_f, idx_a, idx_dx, idx_dxn;
    unsigned long idx_m, idx_m0, idx_mw, idx_mw0, idx_up_f;
    unsigned long idx_df, idx_up_df, idx_fs, idx_dq;
    unsigned long nres_times_t;

    unsigned int nfxi = QUASOARE_GRAD_NFLUXES_INPUTS;
    unsigned int nfxp = QUASOARE_GRAD_NFLUXES_POTENTIAL;
    unsigned int nfxo = QUASOARE_GRAD_NFLUXES_OUTPUTS;
    unsigned int nipmd = QUASOARE_GRAD_INPUT_MAPPING_LASTDIM;
    unsigned int ncoefs = QUASOARE_GRAD_NPIECEWISE_PARAMS;

    //fprintf(stdout, "\n\nDimensions:\n");
    //fprintf(stdout, "nalphas     = %d\n", nalphas);
    //fprintf(stdout, "nreservoirs = %d\n", nreservoirs);
    //fprintf(stdout, "nvariables  = %d\n", nvariables);
    //fprintf(stdout, "nval        = %d\n\n", nval);
    //fprintf(stdout, "nfxi   = %d\n", nfxi);
    //fprintf(stdout, "nfxp   = %d\n", nfxp);
    //fprintf(stdout, "nfxo   = %d\n", nfxo);
    //fprintf(stdout, "nipmd  = %d\n", nipmd);
    //fprintf(stdout, "ncoefs = %d\n", ncoefs);

    /* Variables related to store */
    unsigned int current_reservoir_id;
    double gamma;
    double Qstars_timestep[QUASOARE_GRAD_NFLUXES_POTENTIAL];
    double x0_tmp;
    double a0, a1;

    /* Variables related to upstream input mapping */
    unsigned int ulink, resup_id, resup_ofx_id, resdown_pfx_id;
    double input_weight;

    /* Variables related to gradients */
    unsigned int dvar_res_id;
    unsigned int dvar_type_id;

    /* we do not store the number of iterations
     * This is a dummy variable */
    unsigned int niter[1];

    if(nreservoirs >= QUASOARE_GRAD_INPUT_MAPPING_MISSINGRESERVOIRID)
        return QUASOARE_GRAD_NRESERVOIRS_TOOLARGE;

    unsigned int missid = QUASOARE_GRAD_INPUT_MAPPING_MISSINGRESERVOIRID;

    /* Initialise storage and diff storage -> no initial diff storage */
    for(res = 0; res < nreservoirs; res++) {
        x[res] = x0[res];

        idx_dx = res * nvariables;
        for(dvar = 0; dvar < nvariables; dvar ++)
            dx[idx_dx + dvar] = 0.;
    }

    int jalpha_ini[1];

    /* timestep loop */
    for(t = 0; t < nval; t++) {

        /* Variable used to speed up index computations */
        nres_times_t = nreservoirs * t;

        /* index of flux derivatives for current timestep */
        idx_df = nres_times_t * nfxo * nvariables;

        /* loop through reservoirs */
        for(res = 0; res < nreservoirs; res++) {
            //fprintf(stdout, "\n\n\n--- t=%d res=%d ---\n", t, res);
            current_reservoir_id = res;

            /* Data indexes */
            idx_q = (nres_times_t + res) * nfxp;
            idx_fs = res * nfxi;
            idx_c = nfxi * (nalphas - 1) * ncoefs * res;
            idx_a = nalphas * res;
            idx_x = nres_times_t + res;
            idx_dx = (nres_times_t + res) * nvariables;
            idx_f = (nres_times_t + res) * nfxo;
            idx_m0 = nreservoirs * nfxo * nipmd * res;
            idx_mw0 = nreservoirs * nfxo * res;

            /* .. next time step */
            idx_xn = nres_times_t + nreservoirs + res;
            idx_dxn = (nres_times_t + nreservoirs + res) * nvariables;

            //fprintf(stdout, "\t=> Index values\n");
            //fprintf(stdout, "\tidx_q   = %d\n", idx_q);
            //fprintf(stdout, "\tidx_fs  = %d\n", idx_fs);
            //fprintf(stdout, "\tidx_c   = %d\n", idx_c);
            //fprintf(stdout, "\tidx_a   = %d\n", idx_a);
            //fprintf(stdout, "\tidx_x   = %d\n", idx_x);
            //fprintf(stdout, "\tidx_dx  = %d\n", idx_dx);
            //fprintf(stdout, "\tidx_f   = %d\n", idx_f);
            //fprintf(stdout, "\tidx_m0  = %d\n", idx_m0);
            //fprintf(stdout, "\tidx_xn  = %d\n", idx_xn);
            //fprintf(stdout, "\tidx_dxn = %d\n", idx_dxn);
            //fprintf(stdout, "\tidx_df  = %d\n", idx_df);

            /* Initialise jalpha_ini */
            if(t == 0) {
                a0 = alphas[idx_a];
                a1 = alphas[idx_a + nalphas - 1];
                *jalpha_ini = (int)(nalphas * (x0[res] - a0) / (a1 - a0));
            }

            /* initialise the derivatives of the 3 inputs */
            for(dvar = 0; dvar < nvariables; dvar ++) {
                dvar_res_id = variables_reservoir_id[dvar];
                dvar_type_id = variables_type_id[dvar];

                if(dvar_res_id >= nreservoirs || dvar_res_id < 0)
                   return QUASOARE_GRAD_RESERVOIRID_OUTOFBOUNDS;

                for(inp = 0; inp < nfxi; inp++) {
                    idx_dq = nfxi * dvar + inp;
                    dQstars_ext[idx_dq] = 0;
                }
            }

            /* Get reservoir capacity */
            gamma = gammas[res];

            /* Input data. Initialise to 0 if nan */
            Qstars_timestep[0] = Qstars[idx_q];
            if(isnan(Qstars_timestep[0]))
                Qstars_timestep[0] = 0.;

            Qstars_timestep[1] = Qstars[idx_q + 1];
            if(isnan(Qstars_timestep[1]))
                Qstars_timestep[1] = 0.;

            /* Loops through upstream links to compute input
             * and derivatives of input for the current reservoir */
            //fprintf(stdout, "\t=> Get upstream fluxes\n");
            for(ulink = 0; ulink < nreservoirs * nfxo; ulink++) {
                idx_m = idx_m0 + ulink * nipmd;
                resup_id = input_mapping[idx_m];

                /* No more links ... we break */
                if(resup_id == missid)
                    break;

                 resup_ofx_id = input_mapping[idx_m + 1];
                 if(resup_ofx_id >= QUASOARE_GRAD_NFLUXES_OUTPUTS)
                    return QUASOARE_GRAD_FLUXID_OUTOFBOUNDS;

                 resdown_pfx_id = input_mapping[idx_m + 2];
                 if(resdown_pfx_id >= QUASOARE_GRAD_NFLUXES_POTENTIAL)
                    return QUASOARE_GRAD_FLUXID_OUTOFBOUNDS;

                /* input weight */
                idx_mw = idx_mw0 + ulink;
                input_weight = input_mapping_weights[idx_mw];

                /* Index of upstream flux */
                idx_up_f = (nres_times_t + resup_id) * nfxo + resup_ofx_id;

                /* Affect flux */
                Qstars_timestep[resdown_pfx_id] += input_weight * fluxes[idx_up_f];

                //fprintf(stdout, "\t\t(R%d,F%d) -> (R%d,F%d) w=%3.3e x fx=%3.3e = %3.3e\n",
                //        resup_id, resup_ofx_id, res, resdown_pfx_id,
                //        input_weight, fluxes[idx_up_f],
                //        Qstars_timestep[resdown_pfx_id]);

                /* Derivative of Qstars */
                for(dvar = 0; dvar < nvariables; dvar++) {
                    dvar_res_id = variables_reservoir_id[dvar];
                    dvar_type_id = variables_type_id[dvar];

                    /* Locate the output flux derivative from the
                     * upstream reservoir */
                    idx_up_df = idx_df + nfxo  * (resup_id + nreservoirs * dvar) + resup_ofx_id;

                    /* Locate the Qstars derivative */
                    idx_dq = nfxi * dvar + resdown_pfx_id;

                    if(dvar_res_id < current_reservoir_id) {
                        /* Variable belongs to a reservoir located upstream.
                         * Compute dQst / dη based on upstream flux derivatives
                         * and their mapping to the current reservoir
                         *
                         * Note: this works if dfluxes have been computed
                         * for upstream reservoirs first. Hence the reservoir
                         * order needs to be upstream -> downstream
                         */
                        dQstars_ext[idx_dq] += input_weight * dfluxes[idx_up_df];
                    }
                    /* Case where variable belongs to downstream reservoir
                     * is ignored because their flux derivatives
                     * do not contribute to the derivatives of
                     * potential flows. Case where variable belongs to
                     * same reservoir is dealt with in the integrate routine.
                     * */
                }
            }
            //fprintf(stdout, "\t\tQst[0] = %3.3e\n", Qstars_timestep[0]);
            //fprintf(stdout, "\t\tQst[1] = %3.3e\n", Qstars_timestep[1]);

            /* Integrate ode */
            //fprintf(stdout, "\t=> Integrate\n");
            ierr = c_grad_integrate(nalphas, nreservoirs, nvariables,
                                    enforce_potential_inflow_pos,
                                    &(alphas[idx_a]),
                                    timestep,
                                    gamma,
                                    input_mapping,
                                    input_mapping_weights,
                                    Qstars_timestep,
                                    dQstars_ext,
                                    &(flux_scalings[idx_fs]),
                                    &(coefs_linear[idx_c]),
                                    current_reservoir_id,
                                    variables_reservoir_id,
                                    variables_type_id,
                                    niter,
                                    jalpha_ini,
                                    &(x[idx_x]),
                                    &(dx[idx_dx]),
                                    &(fluxes[idx_f]),
                                    &(dfluxes[idx_df]));

            //fprintf(stdout, "\n\t=> fluxes t=%d res=%d ierr=%d",
            //        t, res, ierr);
            //for(out=0; out < nfxo; out++)
            //    fprintf(stdout, "\n\t\tQ[%d] = %3.3e", out, fluxes[idx_f + out]);

            //fprintf(stdout, "\n\t=> dfluxes t=%d res=%d", t, res);
            //for(int dvar=0; dvar < nvariables; dvar ++) {
            //    fprintf(stdout, "\n\t\tvar=%d", dvar);
            //    for(int res2=0; res2 < nreservoirs; res2++) {
            //        fprintf(stdout, "\n\t\t\tres=%d\n\t\t\t\t", res2);
            //        for(int o=0; o<nfxo; o++)
            //            fprintf(stdout, "%6.3e ", dfluxes[idx_df + nfxo * nreservoirs * dvar + nfxo  * res2 + o]);
            //    }
            //    fprintf(stdout, "\n\n");
            //}

            /* error management */
            if(ierr > 0) {
                for(out = 0; out < nfxo; out++)
                    fluxes[idx_f + out] = NAN;

                for(dvar = 0; dvar < nvariables; dvar++) {
                    dx[idx_dx + dvar] = NAN;

                    for(out = 0; out < nfxo; out ++)
                        dfluxes[idx_df + nfxo * (res + nreservoirs * dvar) + out] = NAN;
                }

                if(errors == 1)
                    return ierr;
            }

            /* Loop states and diff states */
            if(t < nval - 1) {
                x[idx_xn] = x[idx_x];

                for(dvar = 0; dvar < nvariables; dvar++)
                    dx[idx_dxn + dvar] = dx[idx_dx + dvar];
            }
        }
    }

    return 0;
}


unsigned int c_grad_model_parallel(int nalphas,
                          unsigned int nmodels,
                          unsigned int nreservoirs,
                          unsigned int nvariables,
                          unsigned int nval,
                          unsigned int errors,
                          unsigned int enforce_potential_inflow_pos,
                          double * alphas,
                          double timestep,
                          double * gammas,
                          unsigned int *input_mapping,
                          double *input_mapping_weights,
                          double * flux_scalings,
                          double * x0,
                          unsigned int *variables_reservoir_id,
                          unsigned int *variables_type_id,
                          double *Qstars,
                          double *dQstars_ext,
                          double *coefs_linear,
                          double *x,
                          double *dx,
                          double *fluxes,
                          double *dfluxes) {
    unsigned int ierr = 0;
    unsigned int model;
    unsigned long idx_reservoir;
    unsigned long idx_Qstars;
    unsigned long idx_flux_scalings;
    unsigned long idx_x, idx_dx, idx_flx, idx_dflx;

    for(model = 0; model < nmodels; model ++) {
        idx_reservoir = model * nreservoirs;
        idx_flux_scalings = idx_reservoir * QUASOARE_GRAD_NFLUXES_INPUTS;

        idx_x = idx_reservoir * nval;
        idx_Qstars = idx_x * QUASOARE_GRAD_NFLUXES_POTENTIAL;
        idx_dx = idx_x * nvariables;
        idx_flx = idx_x * QUASOARE_GRAD_NFLUXES_OUTPUTS;
        idx_dflx = idx_x * QUASOARE_GRAD_NFLUXES_OUTPUTS * nvariables;

        ierr = c_grad_model(nalphas, nreservoirs, nvariables,
                            nval, errors, enforce_potential_inflow_pos,
                            alphas,
                            timestep,
                            &(gammas[idx_reservoir]),
                            input_mapping,
                            input_mapping_weights,
                            &(flux_scalings[idx_flux_scalings]),
                            &(x0[idx_reservoir]),
                            variables_reservoir_id,
                            variables_type_id,
                            &(Qstars[idx_Qstars]),
                            dQstars_ext,
                            coefs_linear,
                            &(x[idx_x]),
                            &(dx[idx_dx]),
                            &(fluxes[idx_flx]),
                            &(dfluxes[idx_dflx]));

        if(ierr > 0 && errors == 1)
            return ierr;
    }

    return ierr;
}
