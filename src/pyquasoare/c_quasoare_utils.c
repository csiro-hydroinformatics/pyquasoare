#include "c_quasoare_utils.h"

int c_double_compare(const void *a,const void *b) {
    double *x = (double *) a;
    double *y = (double *) b;

    if (*x < *y)
        return -1;
    else if (*x > *y)
        return 1;
    else
        return 0;
}

double c_compiler_accuracy_kahan(){
    long double t = 3.0;
    return 1.0 - (4.0 / t - 1.0) * t;
}

/* Code copied from
 * https://stackoverflow.com/questions/48979861/numerically-stable-method-for-solving-quadratic-equations

  diff_of_products() computes a*b-c*d with a maximum error <= 1.5 ulp

  Claude-Pierre Jeannerod, Nicolas Louvet, and Jean-Michel Muller,
  "Further Analysis of Kahan's Algorithm for the Accurate Computation
  of 2x2 Determinants". Mathematics of Computation, Vol. 82, No. 284,
  Oct. 2013, pp. 2245-2264
 */
double diff_of_products(double a, double b, double c, double d)
{
    double w = d * c;
    double e = fma(-d, c, w);
    double f = fma(a, b, -w);
    return f + e;
}


int c_quad_constants(double a, double b, double c, double values[3]){
    double Delta = isnull(b * b - 4. * a * c) ? 0. : diff_of_products(b, b, 4. * a, c);
    double qD = sqrt(fabs(Delta)) / 2;
    values[0] = Delta;
    values[1] = qD;
    values[2] = -b / 2. / a;
    /* TODO : Why negative ? it cannot be */
    return qD >= 0. ? 0 : QUASOARE_UTILS_QD_NEGATIVE;
}

double c_eta_fun(double x, double Delta){
    if(Delta<0.)
        return atan(x);
    else
        if(fabs(x) < 1.)
            return -atanh(x);
        else if (fabs(x) > 1.)
            return -atanh(1. / x);
        else
            return x<0 ? INFINITY : -1. * INFINITY;
}

double c_omega_fun(double x, double Delta){
    if(Delta<0.)
        return tan(x);
    else
        return tanh(x);
}


int c_find_alpha(int jalpha, int nalphas, double * alphas, double s0){
    int i, direction;
    double alow, aup;

    if(s0 < alphas[0])
        return -1;

    if(s0 >= alphas[nalphas-1])
        return nalphas - 1;

    i = jalpha < 0 ? 0 : jalpha > nalphas - 2 ? nalphas - 2 : jalpha;
    alow = alphas[i];
    aup = alphas[i + 1];

    if(s0 >= alow && s0 < aup)
        return i;

    direction = s0 > alow ? 1 : -1;
    while (s0 < alow || s0 >= aup) {
        i += direction;
        alow = alphas[i];
        aup = alphas[i + 1];
    }

    return i;
}


int c_get_error_message(int err_code, char message[100]){
    int ierr = 0;
    int len = 100;

    if(err_code == QUASOARE_NFLUXES_TOO_LARGE)
        strncpy(message, "Number of fluxes too large", len);

    else if(err_code == QUASOARE_NALPHAS_TOO_LARGE)
        strncpy(message, "Number of interpolation nodes too large", len);

    else if(err_code == QUASOARE_APPROX_SAMEALPHA)
        strncpy(message, "Collapsed approximation band", len);

    else if(err_code == QUASOARE_TIME_TOOLOW)
        strncpy(message, "Integration time is too low", len);

    else if(err_code == QUASOARE_FAILEDSUMCHECK)
        strncpy(message, "Coefficients sum is not consistent", len);

    else if(err_code == QUASOARE_NFLUXES_TOO_LARGE)
        strncpy(message, "Number of fluxes is too large", len);

    else if(err_code == QUASOARE_NAN_COEFF)
        strncpy(message, "Coefficient is nan", len);

    else if(err_code == QUASOARE_NAN_SCALING)
        strncpy(message, "Scaling factor is nan", len);

    else if(err_code == QUASOARE_NONINCREASING_NODES)
        strncpy(message, "Interpolation nodes are not increasing", len);

    else if(err_code == QUASOARE_NOT_CONTINUOUS)
        strncpy(message, "Function is not continuous", len);

    else if(err_code == QUASOARE_NO_CONVERGENCE)
        strncpy(message, "Algorithm did not converge", len);

    else if(err_code == QUASOARE_STORE_LEVEL_INFINITE)
        strncpy(message, "Store level becomes infinite", len);

    else if(err_code == QUASOARE_NAN_FLUX)
        strncpy(message, "Flux is nan", len);

    else if(err_code == QUASOARE_NAN_INTEGX)
        strncpy(message, "Integral of x is nan", len);

    else if(err_code == QUASOARE_NAN_INTEGX2)
        strncpy(message, "Integral of x^2 is nan", len);

    else if(err_code == QUASOARE_NEGATIVE_FLUX_FUNCTION)
        strncpy(message, "Negative flux function", len);

    else if(err_code == QUASOARE_NEGATIVE_POTENTIAL_INFLOW_FLUX)
        strncpy(message, "Negative value of potential inflow flux", len);

    else if(err_code == QUASOARE_CAPACITY_IS_NEGATIVE_OR_NULL)
        strncpy(message, "Reservoir capacity is negative or null", len);

    else if(err_code == QUASOARE_GRAD_ONLY_ONE_VARIABLE_ALLOWED)
        strncpy(message, "Only one gradient variable allowed", len);

    else if(err_code == QUASOARE_GRAD_IS_NAN)
        strncpy(message, "Gradient is nan", len);

    else if(err_code == QUASOARE_GRAD_IS_INFINITE)
        strncpy(message, "Gradient is infinite", len);

    else if(err_code == QUASOARE_GRAD_ZERO_FLUX_SCALING)
        strncpy(message, "Variable scaling parameter is <=0", len);

    else if(err_code == QUASOARE_GRAD_TYPEID_NOT_FOUND)
        strncpy(message, "Variable type ID not found", len);

    else if(err_code == QUASOARE_GRAD_RESERVOIRID_OUTOFBOUNDS)
        strncpy(message, "Reservoir ID is out of bounds", len);

    else if(err_code == QUASOARE_GRAD_FLUXID_OUTOFBOUNDS)
        strncpy(message, "Flux ID is out of bounds", len);

    else if(err_code == QUASOARE_GRAD_NRESERVOIRS_TOOLARGE)
        strncpy(message, "Number of reservoirs is too large", len);

    else if(err_code == QUASOARE_GRAD_JALPHA_VAR_TOOLARGE)
        strncpy(message, "Flux function point index in gradient variable is too large", len);

    else if(err_code == QUASOARE_GRAD_TYPE_VAR_TOOLARGE)
        strncpy(message, "Flux function type index in gradient variable is too large", len);

    else if(err_code == QUASOARE_UTILS_QD_NEGATIVE)
        strncpy(message, "qD value is negative", len);

    else if(err_code == QUASOARE_BENCH_NSUBDIV_TOO_HIGH)
        strncpy(message, "Number of sub-division too high", len);

    else if(err_code == QUASOARE_BENCH_PARAMS_OUT_OF_BOUNBDS)
        strncpy(message, "Parameters out of bounds", len);

    else if(err_code == QUASOARE_BENCH_INITIALISATION_OUT_OF_BOUNBDS)
        strncpy(message, "Initialisation out of bounds", len);

    else
        strncpy(message, "Error code not found", len);

    return ierr;

}
