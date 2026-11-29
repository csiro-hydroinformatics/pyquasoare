#ifndef __QUASOARE_UTILS__
#define __QUASOARE_UTILS__

#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <errno.h>

/* Define Error messages */
#define QUASOARE_ERROR 1000

#define QUASOARE_APPROX_SAMEALPHA 101
#define QUASOARE_TIME_TOOLOW 102
#define QUASOARE_FAILEDSUMCHECK 103
#define QUASOARE_NFLUXES_TOO_LARGE 104
#define QUASOARE_INTEGRATE_NAN_COEFF 105
#define QUASOARE_NOT_CONTINUOUS 106
#define QUASOARE_NO_CONVERGENCE 107
#define QUASOARE_NAN_COEFF 108
#define QUASOARE_NONINCREASING_NODES 109
#define QUASOARE_NAN_SCALING 110
#define QUASOARE_NEGATIVE_FLUX_FUNCTION 111
#define QUASOARE_NEGATIVE_POTENTIAL_INFLOW_FLUX 112
#define QUASOARE_CAPACITY_IS_NEGATIVE_OR_NULL 113
#define QUASOARE_STORE_LEVEL_INFINITE 114
#define QUASOARE_NAN_FLUX 115
#define QUASOARE_NAN_INTEGX 116
#define QUASOARE_NAN_INTEGX2 117

#define QUASOARE_UTILS_QD_NEGATIVE 501

#define QUASOARE_GRAD_ONLY_ONE_VARIABLE_ALLOWED 601
#define QUASOARE_GRAD_IS_NAN 602
#define QUASOARE_GRAD_IS_INFINITE 603
#define QUASOARE_GRAD_ZERO_FLUX_SCALING 604
#define QUASOARE_GRAD_TYPEID_NOT_FOUND 605
#define QUASOARE_GRAD_RESERVOIRID_OUTOFBOUNDS 606
#define QUASOARE_GRAD_FLUXID_OUTOFBOUNDS 607
#define QUASOARE_GRAD_NRESERVOIRS_TOOLARGE 608

#define QUASOARE_BENCH_NSUBDIV_TOO_HIGH 701
#define QUASOARE_BENCH_PARAMS_OUT_OF_BOUNBDS 702
#define QUASOARE_BENCH_INITIALISATION_OUT_OF_BOUNBDS 702

/* Define small numbers */
#define QUASOARE_EPS 1e-12
#define QUASOARE_ATOL 1e-7
#define QUASOARE_RTOL 1e-5

#define QUASOARE_FLUX_TERM_RTOL1 1e-5
#define QUASOARE_FLUX_TERM_RTOL2 1e-5
#define QUASOARE_FLUX_TERM_ATOL 1e-50

#define QUASOARE_DELTA_ATOL 1e-15

/* Constants */
#define QUASOARE_PI 3.141592653589793238462643383279
#define QUASOARE_LOG2 0.693147180559945286226763982995

/* Define maximum number of fluxes */
#define QUASOARE_NFLUXES_MAX 20

static inline double c_get_nan(void) {
    return NAN;
}

static inline double c_get_inf(void) {
    return INFINITY;
}

static inline int notnan(double x){
    return 1 - isnan(x);
}

static inline int notnull(double x){
    return x < 0 || x > 0 ? 1 : 0;
}

static inline int isnull(double x){
    return 1 - notnull(x);
}

static inline int isequal(double x, double y, double atol, double rtol){
    return fabs(x - y) < atol + rtol * fabs(x) ? 1 : 0;
}

static inline int notequal(double x, double y, double atol, double rtol){
    return 1 - isequal(x, y, atol, rtol);
}

int c_get_nfluxes_max();
double c_compiler_accuracy_kahan();
int c_double_compare(const void *a,const void *b);

int notnan(double x);
int isnull(double x);
int notnull(double x);
int isequal(double x, double y, double atol, double rtol);
int notequal(double x, double y, double atol, double rtol);

double diff_of_products(double a, double b, double c, double d);

int c_quad_constants(double a, double b, double c, double values[3]);
double c_eta_fun(double x, double Delta);
double c_omega_fun(double x, double Delta);
int c_find_alpha(int jalpha, int nalphas, double * alphas, double s0);

int c_get_error_message(int err_code, char message[100]);

#endif
