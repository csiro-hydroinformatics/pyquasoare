
#include <stdio.h>
#include "../../src/pyquasoare/c_quasoare_utils.h"
#include "../../src/pyquasoare/c_quasoare_core.h"

/**
* Code to solve the reservoir equation associated
* with the VIC soil moisture model as per Kavetski
* et al. (2006):
*
* dS/dt = P*(1-S/Smax)^alpha -Kb(S/Smax)^beta
*            -E[1-(1-S/Smax)^gamma]
*
* where P is rain and E is PET.
*
* In this implementation, the model is re-written as
*
* du/dt =   P / Smax
*         - P / Smax  * [1 - (1-u)^alpha]
*         - Kb / Smax * u^beta
*         - E / Smax  * [1 - (1-u)^gamma]
*
* where u = S / Smax
*
* Introducing the flux scaling factors, we finally obtain
*
* du/dt =  sc1 * f1(u)  ->  f1(u) = 1 (constant)        sc1 = P/Smax
*        + sc2 * f2(u)  ->  f2(u) = -1 + (1 - u)^alpha  sc2 = P/Smax
*        + sc3 * f3(u)  ->  f3(u) = -u^beta             sc3 = Kb/Smax
*        + sc4 * f4(u)  ->  f4(u) = -1 + (1 - u)^gamma  sc4 = E/Smax
*
* Kavetski, D., G. Kuczera, and S. W. Franks (2006),
* Bayesian analysis of input uncertainty in hydrological
* modeling: 2. Application, Water Resour. Res., 42,
* W03408, doi:10.1029/2005WR004376.
*/

/* Basic random number generation to simulate
 * climate inputs */
double rnd(){
    return (double)rand() / (double)RAND_MAX;
}

double clip(double x) {
    return x < 0 ? 0 : x > 1 ? 1 : x;
}

int main(){
    /* Set interpolation nodes - more refined close to
    * the edges to better represent non-linearities
    */
    int nalphas_nodes = 12;
    double alphas_nodes[12] = {-0.01, 0, 0.03, 0.12, 0.25, 0.41,
                         0.59, 0.75, 0.88, 0.97, 1., 1.01};

    /* Coefficient matrices : 4 fluxes x 11 interpolation bands x 3 coefs
        -> 132 elements in coefs */
    int nfluxes = 4;
    double coefs[132];

    /* Model parameters */
    double Smax = 100;
    double alpha = 0.2;
    double beta = 0.5;
    double gamma = 2.;
    double Kb = 1.;

    /* Compute interpolation coefficients */
    fprintf(stdout, "\n\n.. Computing interpolation coefficients\n");
    int approx_opt = 1; /* Monotonous interpolation */
    int i, j, idx;
    double a0, a1, am, x0, xm, x1, f0, f1, fm;
    double co[3];

    for (i = 0; i < nalphas_nodes - 1; i++){
        fprintf(stdout, "\n");

        a0 = alphas_nodes[i];
        x0 = clip(a0);

        a1 = alphas_nodes[i+1];
        x1 = clip(a1);

        am = (a0 + a1) / 2;
        xm = clip(am);
        fprintf(stdout, "a0=%7.3f am=%7.3f a1=%7.3f\n",
                a0, am, a1);

        for(j = 0; j < nfluxes; j++){
            if(j == 0){
                // Rainfall
                f0 = 1;
                f1 = 1;
                fm = 1;
            }
            else if (j == 1) {
                /* Effective rainfall */
                f0 = -1 + pow(1 - x0, alpha);
                f1 = -1 + pow(1 - x1, alpha);
                fm = -1 + pow(1 - xm, alpha);
            }
            else if (j == 2) {
                /* Baseflow */
                f0 = -pow(x0, beta);
                f1 = -pow(x1, beta);
                fm = -pow(xm, beta);
            }
            else if (j==3) {
                /* Actual ET */
                f0 = -1 + pow(1 - x0, gamma);
                f1 = -1 + pow(1 - x1, gamma);
                fm = -1 + pow(1 - xm, gamma);
            }

            /* Compute coefficients */
            c_quad_coefficients(approx_opt, a0, a1, f0, f1, fm, co);
            fprintf(stdout, "[alpha %2d] Fx#%2d : f=%7.2f %7.2f %7.2f"
                    " >> a=%7.2f b=%7.2f c=%7.2f\n",
                    i, j, f0, fm, f1, co[0], co[1], co[2]);

            /* Store coefficients in matrices */
            idx = (nalphas_nodes - 1) * 3 * j + 3 * i;
            coefs[idx] = co[0];
            coefs[idx + 1] = co[1];
            coefs[idx + 2] = co[2];
        }
    }

    /* Setup ODE */
    int jalpha_ini[1] = {0};
    double Pzero = 0.1, w, P, E;
    double s0 = 0.5; /* Initial condition */
    double timestep = 1.; /* Daily simulation */
    int ndays = 3650; /* Assume a daily simulation of 10 years */
    double flux_scalings[4];
    int niter[1];
    double s1[1];
    double fluxes[4];

    /* Print header in result file */
    FILE *fp = fopen("example_vicmod.csv", "w");
    fprintf(fp, " time, it,       P,        E,        S,     Peff,    Bflow,      AET\n");

    /* integrate */
    //ndays = 50;
    fprintf(stdout, "\n\n.. Starting simulation (%d days)\n", ndays);
    for(i = 0; i < ndays; i++){
        if(i % 200 == 0)
            fprintf(stdout, ".. Timestep %4d/%4d\n", i+1, ndays);

        /* Generate rain and PET values - replace with obs data ! */
        w = rnd();
        P =  w > Pzero ? -log(w) * 5 : 0; // Exponential distrib with 5 mm and 10% zero
        E =  sin((double)i / 365 * 3.14159) * 1.5 + 3; // Seasonally varying PET with between 3 and 5 mm

        /* Set flux scaling factors */
        flux_scalings[0] = P / Smax;
        flux_scalings[1] = P / Smax;
        flux_scalings[2] = Kb / Smax;
        flux_scalings[3] = E / Smax;

        /* Integrate over timestep */

        c_quad_integrate(nalphas_nodes, nfluxes, alphas_nodes, flux_scalings,
                         coefs, 0, jalpha_ini, s0, timestep,
                         niter, s1, fluxes);

        /* Store */
        fprintf(fp, "%5d,%3d,%8.2f, %8.2f, %8.2f, %8.2f, %8.2f, %8.2f\n",
                i, niter[0], P, E, Smax*s1[0], -Smax*fluxes[1],
                -Smax * fluxes[2], -Smax * fluxes[3]);

        /* Loop */
        s0 = s1[0];
    }
    fclose(fp);
    fprintf(stdout, ".. process completed\n");
    return 0;
}
