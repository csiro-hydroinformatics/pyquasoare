import warnings

import numpy as np
import pandas as pd

from pyquasoare import approx, has_c_module
from pyquasoare.models import error_management, errors_check, get_errorsid

if has_c_module():
    import c_pyquasoare_grad
else:
    raise ImportError("Cannot run quasoare without C module."
                      + " Please compile C code")

NFLUXES_POTENTIAL = c_pyquasoare_grad.NFLUXES_POTENTIAL
NFLUXES_INPUTS = c_pyquasoare_grad.NFLUXES_INPUTS
NFLUXES_OUTPUTS = c_pyquasoare_grad.NFLUXES_OUTPUTS
NPIECEWISE_PARAMS = c_pyquasoare_grad.NPIECEWISE_PARAMS
INPUT_MAPPING_LASTDIM = c_pyquasoare_grad.INPUT_MAPPING_LASTDIM
INPUT_MAPPING_MISSINGRESERVOIRID = c_pyquasoare_grad.INPUT_MAPPING_MISSINGRESERVOIRID

IFLUX_INFLOW = c_pyquasoare_grad.IFLUX_INFLOW
IFLUX_DEMAND = c_pyquasoare_grad.IFLUX_DEMAND
IFLUX_DRAINAGE = c_pyquasoare_grad.IFLUX_DRAINAGE
IFLUX_BYPASS = c_pyquasoare_grad.IFLUX_BYPASS
IFLUX_SHORTFALL = c_pyquasoare_grad.IFLUX_SHORTFALL
IFLUX_OUTFLOW = c_pyquasoare_grad.IFLUX_OUTFLOW

VARTYPE_CAPACITY = c_pyquasoare_grad.VARTYPE_CAPACITY
VARTYPE_SCALING_INFLOW = c_pyquasoare_grad.VARTYPE_SCALING_INFLOW
VARTYPE_SCALING_DEMAND = c_pyquasoare_grad.VARTYPE_SCALING_DEMAND
VARTYPE_SCALING_DRAINAGE = c_pyquasoare_grad.VARTYPE_SCALING_DRAINAGE
VARTYPE_FLUXFUN_INFLOW = c_pyquasoare_grad.VARTYPE_FLUXFUN_INFLOW
VARTYPE_FLUXFUN_DEMAND = c_pyquasoare_grad.VARTYPE_FLUXFUN_DEMAND
VARTYPE_FLUXFUN_DRAINAGE = c_pyquasoare_grad.VARTYPE_FLUXFUN_DRAINAGE

COMPARE_REPORT_PROBS = [0, 50, 90]

def thresh_smooth(x, eps):
    return  np.maximum(x, 0) / np.sqrt(x**2 + eps**2)

FLUX_FUNCTIONS = {
    "transluent": [
        lambda x: x * 0.,
        lambda x: x * 0.,
        lambda x: x * 0.
        ],
    "gr4jprod": [
        lambda x: 1 - np.clip(x, 0, 1)**2,
        lambda x: np.clip(x, 0, 1) * (2 - np.clip(x, 0, 1)),
        lambda x: 4**3/9**4 * np.maximum(x, 0)**5
        ],
    "gr2mprod": [
        lambda x: 1 - np.clip(x, 0, 1)**2,
        lambda x: np.clip(x, 0, 1) * (2 - np.clip(x, 0, 1)),
        lambda x: np.maximum(x, 0)**4 / 3.
        ],
    "gr4jroute": [
        # NOTE: this routing reservoir can store more than X3.
        #       in this case, the flux functions become linear
        #       if the store exceeds max(alphas). This is
        #       not the GR4J behaviour.
        #       TODO: add a version of this reservoir with bounded
        #       demand when > 0
        #
        #       Could use a cap function such as
        #       h(x) = (x - sqrt(1e-2 + x^2)) / 2 + 1
        #       and set demand as
        #       d(x) = h(d0(x) - 1)
        #       where d0 is the current demand function
        lambda x: 0.9 * np.ones_like(x),
        lambda x: np.maximum(x, 0.)**3.5,
        lambda x: np.maximum(x, 0.)**5 / 4
        ],
    "gr2mroute": [
        # NOTE: this routing reservoir can store more than X3.
        #       in this case, the flux functions become linear
        #       if the store exceeds max(alphas). This is
        #       not the GR2M behaviour.
        #       TODO: add a version of this reservoir with bounded
        #       demand when > 0
        lambda x: np.ones_like(x),
        lambda x: np.maximum(x, 0.),
        lambda x: np.maximum(x, 0.)**2
        ],
    "quadrouting": [
        lambda x: np.ones_like(x),
        lambda x: np.ones_like(x),
        lambda x: np.maximum(x, 0.)**2
        ],
    "linrouting": [
        lambda x: np.ones_like(x),
        lambda x: np.ones_like(x),
        lambda x: np.maximum(x, 0.)
        ],
    "openwater": [
        lambda x: np.where(x < 1., 1., 0.),
        lambda x: np.where(x > 0., 1., 0.),
        lambda x: np.where(x < 1., 0., (x - 1) * 1e3)
        ],
    "openwatersmooth": [
        lambda x: np.where(x < 1., thresh_smooth(1 - x, 1e-2), 0.),
        lambda x: np.where(x > 0., thresh_smooth(x, 1e-2), 0.),
        lambda x: np.where(x < 1., 0., (x - 1) * 1e3)
        ]
}

# -- utility function --
def get_alphas(nalphas, amin=0, amax=1.,
               nreservoirs=1,
               eps=1e-5):
    if eps <= 0:
        errmsg = f"Expected eps > 0, got {eps:0.1e}"
        raise ValueError(errmsg)

    a0 = amin + 2 * eps
    a1 = amax - 2 * eps
    if a0 >= a1:
        errmsg = f"Expected amin + 2eps < amax - 2eps, got {a0:0.1e} / {a1:0.2e}"
        raise ValueError(errmsg)

    if nalphas < 8:
        errmsg = f"Expected nalphas >= 8, got {nalphas}"
        raise ValueError(errmsg)

    alphas = [amin - eps, amin, amin + eps] \
             + np.linspace(a0, a1, nalphas - 6).tolist() \
             + [amax - eps, amax, amax + eps]
    return np.repeat(np.array(alphas)[None, :], nreservoirs, axis=0)


def lin_coefficient_matrix(funs, alphas, out=None):
    if len(funs) != NFLUXES_INPUTS:
        raise ValueError(f"Expected {NFLUXES_INPUTS} flux functions, got {len(funs)}.")

    nalphas = len(alphas)
    shape = (NFLUXES_INPUTS, nalphas - 1, 2)
    if out is None:
        out = np.empty(shape)
    else:
        if out.shape != shape:
            errmsg = f"Expected out of shape {shape}, got {out.shape}."
            raise ValueError(errmsg)

    for ifun, fun in enumerate(funs):
        fa = fun(alphas)
        out[ifun, :, 0] = fa[:-1]
        out[ifun, :, 1] = fa[1:]

    return out


def grad_vartype_id_to_specs(nalphas, type_id):
    nalphas = np.int32(nalphas)
    type_id = np.uint32(type_id)
    specs = np.zeros(3, dtype=np.uint32)

    ierr = c_pyquasoare_grad.grad_vartype_id_to_specs(nalphas,
                                                      type_id,
                                                      specs)

    name = "c_pyquasoare_grad.grad_vartype_id_to_spec"
    error_management("raise", ierr, name)

    type_var = specs[0]
    flux_id = specs[1]
    jalpha_var = specs[2]

    return type_var, flux_id, jalpha_var


# -- comparison functions --
def isabove(abs_y, prob):
    thresh = np.percentile(abs_y, prob, axis=0)[None, :]
    return np.where(abs_y > thresh, 1., np.nan)


def compare_denom(abs_y, eps=1e-3):
    if np.any(abs_y < 0):
        errmsg = "Denominator data needs to be >=0."
        raise ValueError(errmsg)

    #means = np.mean(abs_y, axis=0)[None, :]
    #maxs = np.max(abs_y, axis=0)[None, :]
    #shift = eps1 + eps2 * means
    #shift[maxs < eps1] = np.nan
    #return abs_y + shift

    den = abs_y.std(axis=0)
    means = np.mean(abs_y, axis=0)
    den[means < eps] = np.nan
    return den[None, :] + eps


def compare(y0, y1, eps=1e-3, report_probs=COMPARE_REPORT_PROBS):
    ay0 = np.abs(y0)
    den = compare_denom(ay0, eps)
    err = np.abs(y1 - y0) / den

    emean = pd.Series(np.nan, index=report_probs)
    stats = {}
    for prob in report_probs:
        err_above = err * isabove(ay0, prob)

        with warnings.catch_warnings():
            # removes nan mean warning
            warnings.simplefilter("ignore")
            em = np.nanmean(err_above, axis=0)

        em[np.isnan(em)] = 0.
        emean[prob] = em.max()
        stats[prob] = em

    return emean, stats


# -- code modelling functions --

def grad_reservoir(alphas, gamma,
                   Qstars,
                   coefs_linear,
                   timestep=1.,
                   x0=0.5,
                   full_gradient=False,
                   flux_scalings=None,
                   x=None,
                   dx=None,
                   fluxes=None,
                   dfluxes=None,
                   niter=None,
                   enforce_potential_inflow_pos=True,
                   errors="ignore"):
    """ Integrate the approximate reservoir equation with initial initial
    condition x0 over a series of P timesteps. The reservoir is
    characterised by the following differential equation:

    dx/dt = Qstar1 / Γ × f1(x) + Qstar2 × Γ * f2(x) - Γ / Δ × f3(x)

    where Qstar1 (inflow) and Qstar2 (demand) are potential fluxes, Γ is the reservoir
    capacity and Δ is the timestep, and fi are flux functions that
    are assumed to be positive.

    The output integrated fluxes are defined as

    Q[i] = Qstar[i] × integral( fi(x), t=0 .. Δ)

    Hence, 3 output fluxes are defined in this way. In addition, 3 other fluxes
    correspond to:
    Q[4] = Qstar[1] - Q[1]   # Inflow bypass around the reservoir
    Q[5] = Qstar[2] - Q[2]   # Demand shortfall
    Q[6] = - Q[4] + Q[3]       # Total outflow

    The flux functions fi are approximated by piecewise linear
    interpolation functions that are defined by
    - interpolation nodes alphas
    - interpolation coefficients coefs_linear

    Parameters
    ----------
    alphas : np.ndarray
        Approximation nodes. Vector of length M.
        Should be strictly increasing, i.e. alphas[i] > alphas[i-1]
    gamma : float
        Reservoir capacity
    x0 : float
        Initial condition
    Qstars : np.ndarray
        Timeseries of the 2 potential fluxes.
        This is a 2D array of dimension [N X 2] with N the number of timesteps.
    coefs_linear: np.ndarray
        Linear interpolation coefficients for the 3 flux functions and each
        interpolation band. This is a 3D array of size [3 x M-1 x 2].
        There are 2 coefficients (linear interpolation) for each of the 3 input
        fluxes and each  of the M-1 interpolation bands (see argument 'alphas').
    timestep : float
        Integration time step.
    dx0 : np.array
        Initial derivative condition against independent variables.
        Here we assume that we seek the derivative of the output fluxes
        against all possible types of  independent variables.
        By default, this vector is initialised to an vector of 0.
    flux_scalings : np.array
        Scaling factors applied to each flux.
        This is a vector of size NFLUXES_INPUTS.
        By default, this vector is initialised to an vector of 1.
    fluxes, dfluxes, x, dx, dQstars_ext : np.ndarray
        Arrays used by for computation "in place", i.e.
        when output arrays are not allocated within the
        function. This is useful if the function is used repeatedly.
        If None, the arrays are allocated during every function run.
    enforce_potential_inflow_pos: bool
        Verifies that potential inflows are always positive.
    errors: str
        - if 'ignore', then skip over error during time step integration
        - if 'raise', throw a ValueError.
        - if 'warn', throw a warning.

    Returns
    -------
    niter : np.ndarray
        Number of iterations (i.e. number of interpolation bands crossed).
        Vector of length P (one number for each timestep).
    x : np.ndarray
        Final value of x at the end of each timestep.
        Vector of length P.
    dx : np.ndarray
        Derivative of x against each independent variable at the end of each timestep.
        Array of size [P, Q] where Q is the number of independent variables
        (see dx0 argument above).
    fluxes : np.ndarray
        Integrated output fluxes for each timestep.
        Matrix of size [P, NO] (one value for each timestep and each flux)
        where NO is the number of outputs fluxes (constant NFLUXES_OUTPUTS).
    dfluxes : np.ndarray
        Derivative of the integrated output fluxes for each timestep.
        Array of size [P, Q, NO] (one value for each timestep and each flux)
        where NO is the number of outputs fluxes (constant NFLUXES_OUTPUTS).

    See Also
    --------
    approx.quad_fun : Approximation function.
    approx.quad_coefficient_matrix : Obtain interpolation coefficients.
    integrate.quad_forward : Integrate ODE forward.
    integrate.quad_integrate : Integrate ODE forward.
    """
    errors_check(errors)
    nval = Qstars.shape[0]
    enforce_potential_inflow_pos = int(enforce_potential_inflow_pos)
    full_gradient = int(full_gradient)
    nvariables = 4
    if full_gradient:
        nvariables += len(alphas) * 3

    if flux_scalings is None:
        flux_scalings = np.ones(NFLUXES_INPUTS)

    if niter is None:
        niter = np.zeros(nval, dtype=np.int32)

    if x is None:
        x = np.zeros(nval, dtype=np.float64)

    if dx is None:
        dx = np.zeros((nval, nvariables), dtype=np.float64)

    if fluxes is None:
        fluxes = np.zeros((nval, NFLUXES_OUTPUTS), dtype=np.float64)

    if dfluxes is None:
        dfluxes = np.zeros((nval, nvariables, NFLUXES_OUTPUTS),
                           dtype=np.float64)

    ierrors = get_errorsid(errors)
    ierr = c_pyquasoare_grad.grad_reservoir(ierrors,
                                            enforce_potential_inflow_pos,
                                            full_gradient,
                                            alphas,
                                            timestep,
                                            gamma,
                                            flux_scalings,
                                            x0,
                                            Qstars,
                                            coefs_linear,
                                            niter,
                                            x,
                                            dx,
                                            fluxes,
                                            dfluxes)
    name = "c_pyquasoare_grad.grad_reservoir"
    error_management(errors, ierr, name)

    return niter, x, dx, fluxes, dfluxes


def grad_model(alphas, gammas,
               input_mapping,
               input_mapping_weights,
               x0,
               variables_reservoir_id,
               variables_type_id,
               Qstars,
               coefs_linear,
               timestep=1.,
               flux_scalings=None,
               x=None,
               dx=None,
               fluxes=None,
               dfluxes=None,
               niter=None,
               dQstars_ext=None,
               enforce_potential_inflow_pos=True,
               errors="ignore"):
    nreservoirs = alphas.shape[0]
    nval = Qstars.shape[0]
    enforce_potential_inflow_pos = int(enforce_potential_inflow_pos)

    if variables_reservoir_id is None:
        variables_reservoir_id = np.arange(nreservoirs, dtype=np.int32)
    nvariables = variables_reservoir_id.shape[0]

    if flux_scalings is None:
        flux_scalings = np.ones((nreservoirs, NFLUXES_INPUTS))

    if x is None:
        x = np.zeros((nval, nreservoirs), dtype=np.float64)

    if dx is None:
        dx = np.zeros((nval, nreservoirs, nvariables), dtype=np.float64)

    if fluxes is None:
        fluxes = np.zeros((nval, NFLUXES_OUTPUTS), dtype=np.float64)

    if dfluxes is None:
        dfluxes = np.zeros((nval, nvariables, NFLUXES_OUTPUTS),
                           dtype=np.float64)

    if dQstars_ext is None:
        dQstars_ext = np.zeros((nvariables, NFLUXES_INPUTS), dtype=np.float64)

    ierrors = get_errorsid(errors)
    ierr = c_pyquasoare_grad.grad_model(ierrors,
                                        enforce_potential_inflow_pos,
                                        alphas,
                                        timestep,
                                        gammas,
                                        input_mapping,
                                        input_mapping_weights,
                                        flux_scalings,
                                        x0,
                                        variables_reservoir_id,
                                        variables_type_id,
                                        Qstars,
                                        dQstars_ext,
                                        coefs_linear,
                                        x,
                                        dx,
                                        fluxes,
                                        dfluxes)
    name = "c_pyquasoare_grad.grad_model"
    error_management(errors, ierr, name)

    return x, fluxes, dfluxes


def grad_model_parallel(alphas, gammas,
                        input_mapping,
                        input_mapping_weights,
                        x0,
                        variables_reservoir_id,
                        variables_type_id,
                        Qstars,
                        coefs_linear,
                        timestep=1.,
                        flux_scalings=None,
                        x=None,
                        dx=None,
                        fluxes=None,
                        dfluxes=None,
                        niter=None,
                        dQstars_ext=None,
                        enforce_potential_inflow_pos=True,
                        errors="ignore"):
    nreservoirs = alphas.shape[0]
    nmodels = Qstars.shape[0]
    nval = Qstars.shape[1]
    enforce_potential_inflow_pos = int(enforce_potential_inflow_pos)

    if variables_reservoir_id is None:
        variables_reservoir_id = np.arange(nreservoirs, dtype=np.int32)
    nvariables = variables_reservoir_id.shape[0]

    if flux_scalings is None:
        flux_scalings = np.ones((nreservoirs, NFLUXES_INPUTS))

    if x is None:
        x = np.zeros((nmodels, nval, nreservoirs), dtype=np.float64)

    if dx is None:
        dx = np.zeros((nmodels, nval, nreservoirs, nvariables), dtype=np.float64)

    if fluxes is None:
        fluxes = np.zeros((nmodels, nval, NFLUXES_OUTPUTS), dtype=np.float64)

    if dfluxes is None:
        dfluxes = np.zeros((nmodels, nval, nvariables, NFLUXES_OUTPUTS),
                           dtype=np.float64)

    if dQstars_ext is None:
        dQstars_ext = np.zeros((nvariables, NFLUXES_INPUTS), dtype=np.float64)

    ierrors = get_errorsid(errors)
    ierr = c_pyquasoare_grad.grad_model_parallel(ierrors,
                                                 enforce_potential_inflow_pos,
                                                 alphas,
                                                 timestep,
                                                 gammas,
                                                 input_mapping,
                                                 input_mapping_weights,
                                                 flux_scalings,
                                                 x0,
                                                 variables_reservoir_id,
                                                 variables_type_id,
                                                 Qstars,
                                                 dQstars_ext,
                                                 coefs_linear,
                                                 x,
                                                 dx,
                                                 fluxes,
                                                 dfluxes)
    name = "c_pyquasoare_grad.grad_model_parellel"
    error_management(errors, ierr, name)

    return x, fluxes, dfluxes


# -- Classes to handle networks --
class GradNetworkLink:
    def __init__(self,
                 upstream_reservoir_id,
                 upstream_output_flux_id,
                 downstream_reservoir_id,
                 downstream_potential_flux_id,
                 weight, nres):
        if nres >= INPUT_MAPPING_MISSINGRESERVOIRID:
            errmsg = f"nreservoirs cannot exceed {INPUT_MAPPING_MISSINGRESERVOIRID}."
            raise ValueError(errmsg)
        self.nreservoirs = nres

        upid = int(upstream_reservoir_id)
        if upid >= nres or upid < 0:
            errmsg = "Expected upstream reservoir id in"\
                     + f" [0, {nres}-1], got {upid}"
            raise ValueError(errmsg)

        upoid = int(upstream_output_flux_id)
        if upoid >= NFLUXES_OUTPUTS or upoid < 0:
            errmsg = "Expected upstream reservoir output id in"\
                     + f" [0, {NFLUXES_OUTPUTS}-1], got {upoid}"
            raise ValueError(errmsg)

        downid = int(downstream_reservoir_id)
        if downid >= nres or downid < 0:
            errmsg = "Expected downstream reservoir id in"\
                     + f" [0, {nres}-1], got {downid}"
            raise ValueError(errmsg)

        downiid = int(downstream_potential_flux_id)
        if downiid >= NFLUXES_POTENTIAL or downiid < 0:
            errmsg = "Expected downstream reservoir input id in"\
                     + f" [0, {NFLUXES_POTENTIAL}-1], got {downiid}"
            raise ValueError(errmsg)

        if downid == upid:
            errmsg = "Expected downstream reservoir id to "\
                     + " different from upstream reservoir id"
            raise ValueError(errmsg)

        self.upstream_reservoir_id = upid
        self.upstream_output_flux_id = upoid
        self.downstream_reservoir_id = downid
        self.downstream_potential_flux_id = downiid
        self.weight = float(weight)

    def __str__(self):
        upid = self.upstream_reservoir_id
        upoid = self.upstream_output_flux_id
        downid = self.downstream_reservoir_id
        downiid = self.downstream_potential_flux_id
        txt = f"Res{upid:03d}-Out{upoid} -> " \
            + f"Res{downid:03d}-Pot{downiid}" \
            + f" / weight={self.weight:0.2e}"
        return txt

    def clone(self):
        return GradNetworkLink(self.upstream_reservoir_id,
                           self.upstream_output_flux_id,
                           self.downstream_reservoir_id,
                           self.downstream_potential_flux_id,
                           self.weight, self.nreservoirs)


class GradNetwork:
    def __init__(self, nreservoirs):
        if nreservoirs >= INPUT_MAPPING_MISSINGRESERVOIRID:
            errmsg = f"nreservoirs cannot exceed {INPUT_MAPPING_MISSINGRESERVOIRID}."
            raise ValueError(errmsg)

        self.nreservoirs = int(nreservoirs)
        self.links = []
        self._input_mapping = None
        self._input_mapping_weights = None
        self._frozen = False

    def __str__(self):
        txt = ""
        for i, link in enumerate(self.links):
            txt += f"\nLink #{i}: {link}"
        return txt[1:]

    @property
    def frozen(self):
        return self._frozen

    def freeze(self):
        self._frozen = True

    def clone(self):
        netw = GradNetwork(self.nreservoirs)
        for lk in self.links:
            netw.links.append(lk.clone())
        netw._frozen = self.frozen
        return netw

    def reset_input_mapping(self):
        self._input_mapping = None
        self._input_mapping_weights = None

    def get_input_mapping(self):
        nout = NFLUXES_OUTPUTS
        nres = self.nreservoirs
        nipmd = INPUT_MAPPING_LASTDIM

        ipm = self._input_mapping
        ipmw = self._input_mapping_weights
        if ipm is not None and ipmw is not None:
            return ipm, ipmw

        ipm = np.zeros((nres, nres * nout, nipmd), dtype=np.int32)
        ipm[:, :, 0] = INPUT_MAPPING_MISSINGRESERVOIRID

        ipmw = np.zeros((nres, nres * nout), dtype=np.float64)

        for lk in self.links:
            rdid = lk.downstream_reservoir_id
            idid = lk.downstream_potential_flux_id
            ruid = lk.upstream_reservoir_id
            ouid = lk.upstream_output_flux_id

            lks = ipm[rdid]
            ilk = np.where(lks[:, 0] == INPUT_MAPPING_MISSINGRESERVOIRID)[0][0]
            if ilk >= ipm.shape[1]:
                errmsg = "Exceeded the maximum number of inter-reservoir links"
                raise ValueError(errmsg)

            lks[ilk, :] = [ruid, ouid, idid]
            ipmw[rdid, ilk] = lk.weight

        self._input_mapping = ipm
        self._input_mapping_weights = ipmw

        return ipm, ipmw

    def upstream_reservoirs(self, reservoir_id):
        # Recursive function
        def add_upids(rid, upids):
            upids.append(rid)
            for lk in self.links:
                if lk.downstream_reservoir_id == rid:
                    upid = lk.upstream_reservoir_id

                    if len(upids) > 0 and upid == upids[0]:
                        errmsg = "Reservoir receives"\
                                 + " inputs from itself. This is"\
                                 + " cyclical reservoir connection."
                        raise ValueError(errmsg)

                    # Move upstream
                    upids = add_upids(upid, upids)

            return upids

        upids = set(add_upids(reservoir_id, [])[1:])
        if any(u >= reservoir_id for u in upids):
            errmsg = "Some reservoir ids located upstream of reservoir"\
                     + f" #{reservoir_id} are >={reservoir_id}."\
                     + " Please rearrange reservoirs to get lower ids upstream."
            raise ValueError(errmsg)
        return upids

    def add_link(self, upstream_reservoir_id, upstream_output_flux_id,
                 downstream_reservoir_id, downstream_potential_flux_id,
                 weight):
        if self.frozen:
            errmsg = "Network is frozen. Cannot add link."
            raise ValueError(errmsg)

        nres = self.nreservoirs
        lk = GradNetworkLink(upstream_reservoir_id,
                         upstream_output_flux_id,
                         downstream_reservoir_id,
                         downstream_potential_flux_id,
                         weight, nres)
        self.links.append(lk)

        # check non-cyclic
        self.upstream_reservoirs(downstream_reservoir_id)

        # Reser input mapping data to avoid inconsistencies
        self.reset_input_mapping()

    def add_link_outflow(self, upstream_reservoir_id,
                         downstream_reservoir_id,
                         conversion_factor=1.):
        """ Links outflow from upstream to inflow for downstream.
        Weight is -1 because we need to convert the outflow (<0) from
        upstream reservoir to positive inflow to the downstream reservoir.
        """
        if conversion_factor <= 0:
            errmsg = "Expected conversion_factor > 0."
            raise ValueError(errmsg)

        self.add_link(upstream_reservoir_id, IFLUX_OUTFLOW,
                      downstream_reservoir_id, IFLUX_INFLOW,
                      -conversion_factor)

    def add_link_bypass_shortfall(self, upstream_reservoir_id,
                                  downstream_reservoir_id,
                                  conversion_factor=1.):
        """ Links upstram inflow bypass to downstream inflow and
        upstream demand shortfall to downstream demand.
        Weight is -1 because we need to convert the outflow (<0) from
        upstream reservoir to positive inflow to the downstream reservoir.
        """
        if conversion_factor <= 0:
            errmsg = "Expected conversion_factor > 0."
            raise ValueError(errmsg)

        self.add_link(upstream_reservoir_id, IFLUX_BYPASS,
                      downstream_reservoir_id, IFLUX_INFLOW,
                      -conversion_factor)
        self.add_link(upstream_reservoir_id, IFLUX_SHORTFALL,
                      downstream_reservoir_id, IFLUX_DEMAND,
                      -conversion_factor)


# -- Model class --
def isnone(x, name):
    if x is None:
        raise ValueError(f"{name} is not set.")
    return x


class MultiReservoirModel:
    def __init__(self, nreservoirs,
                 nalphas=10,
                 nsubsteps=1,
                 errors="ignore",
                 enforce_potential_inflow_pos=True):
        self._enforce_potential_inflow_pos = enforce_potential_inflow_pos
        nreservoirs = max(1, int(nreservoirs))
        self._network = GradNetwork(nreservoirs)
        self._errors = errors

        self._flux_scalings = np.ones((nreservoirs,
                                       NFLUXES_INPUTS))
        self._flux_scalings_substeps = np.ones((nreservoirs,
                                                NFLUXES_INPUTS))

        self._nsubsteps = max(1, int(nsubsteps))

        nalphas = max(1, int(nalphas))
        self._nalphas = nalphas
        self._alphas = get_alphas(nalphas,
                                  nreservoirs=nreservoirs)
        self._gammas = None
        self._coefs_linear = None
        self.variables_reservoir_id = None
        self.variables_type_id = None
        self._Qstars = None
        self._dQstars_ext = None
        self._x0 = None
        self._x = None
        self._dx = None
        self._fluxes = None
        self._dfluxes = None
        self._fluxes_agg = None
        self._dfluxes_agg = None
        self._niter = None
        self.timestep = None
        self.timestep_agg = None
        self.ntimesteps = None
        self.ntimesteps_agg = None

    def __str__(self):
        txt = "Model description"
        txt += f"\nnreservoirs    : {self.nreservoirs}"
        txt += f"\nnalphas        : {self.nalphas}"
        txt += f"\nnsubsteps      : {self.nsubsteps}"
        txt += f"\nntimesteps_agg : {self.ntimesteps_agg}"
        txt += f"\nnvars          : {self.nvariables}"
        txt += f"\ntimestep_agg   : {self.timestep_agg:0.3f}"
        return txt

    def check_reservoir_id(self, reservoir_id):
        if reservoir_id < 0 or reservoir_id >= self.nreservoirs:
            errmsg = f"Expected reservoir_id in [0, {self.nreservoirs}[."
            raise ValueError(errmsg)

    def check_allocated(self):
        if self.Qstars is None:
            errmsg = "Qstars is not allocated. Run 'allocate'."
            raise ValueError(errmsg)

    @property
    def nreservoirs(self):
        return self.network.nreservoirs

    @property
    def nalphas(self):
        return self._nalphas

    @property
    def nsubsteps(self):
        return self._nsubsteps

    @property
    def nvariables(self):
        return isnone(len(self.variables_reservoir_id),
                      "variables_reservoir_id")

    @property
    def errors(self):
        return self._errors

    @property
    def enforce_potential_inflow_pos(self):
        return self._enforce_potential_inflow_pos

    @property
    def network(self):
        return self._network

    @property
    def coefs_linear(self):
        return self._coefs_linear

    @property
    def variables_specs(self):
        rid = self.variables_reservoir_id
        vid = self.variables_type_id
        if rid is None or vid is None:
            raise ValueError("Variables specifications are not set.")
        return pd.DataFrame({"reservoir_id": rid, "type_id": vid})

    @property
    def alphas(self):
        return isnone(self._alphas, "alphas")

    @property
    def Qstars(self):
        return isnone(self._Qstars, "Qstars")

    @property
    def dQstars_ext(self):
        return isnone(self._dQstars_ext, "dQstars_ext")

    @property
    def x(self):
        return isnone(self._x, "x")

    @property
    def dx(self):
        return isnone(self._dx, "dx")

    @property
    def fluxes(self):
        return isnone(self._fluxes, "fluxes")

    @property
    def dfluxes(self):
        return isnone(self._dfluxes, "dfluxes")

    @property
    def fluxes_agg(self):
        return isnone(self._fluxes_agg, "fluxes_agg")

    @property
    def dfluxes_agg(self):
        return isnone(self._dfluxes_agg, "dfluxes_agg")

    @property
    def niter(self):
        return isnone(self._niter, "niter")

    @property
    def idx_end_timestep_agg(self):
        nsub = self.nsubsteps
        nts = self.ntimesteps
        return np.arange(nsub - 1, nts + nsub - 1, nsub)

    @property
    def gammas(self):
        return isnone(self._gammas, "gammas")

    @gammas.setter
    def gammas(self, value):
        nres = self.nreservoirs
        if isinstance(value, (float, int)):
            self._gammas = value * np.ones(nres)
        else:
            value = np.array(value)
            if value.shape != (nres, ):
                errmsg = f"Expected gammas of dim ({nres},)."\
                         + f" Got {value.shape}."
                raise ValueError(errmsg)

            self._gammas = value.astype(np.float64)

    @property
    def x0(self):
        return isnone(self._x0, "x0")

    @x0.setter
    def x0(self, value):
        nres = self.nreservoirs
        if isinstance(value, (float, int)):
            self._x0 = value * np.ones(nres)
        else:
            value = np.array(value)
            if value.shape != (nres, ):
                errmsg = f"Expected x0 of dim ({nres},)."\
                         + f" Got {value.shape}."
                raise ValueError(errmsg)

            self._x0 = value.astype(np.float64)

    @property
    def flux_scalings(self):
        return isnone(self._flux_scalings, "flux_scalings")

    @flux_scalings.setter
    def flux_scalings(self, value):
        nres = self.nreservoirs
        nfxi = NFLUXES_INPUTS
        if isinstance(value, (float, int)):
            self._flux_scalings = value * np.ones((nres, nfxi))
        else:
            value = np.array(value)
            if value.shape != (nres, nfxi):
                errmsg = f"Expected flux_scalings of dim ({nres},{nfxi})."\
                         + f" Got {value.shape}."
                raise ValueError(errmsg)

            self._flux_scalings = value.astype(np.float64)

    def get_input_mapping(self):
        return self.network.get_input_mapping()

    def add_link(self, upstream_reservoir_id, upstream_output_flux_id,
                 downstream_reservoir_id, downstream_potential_flux_id,
                 weight):
        self.network.add_link(upstream_reservoir_id, upstream_output_flux_id,
                              downstream_reservoir_id, downstream_potential_flux_id,
                              weight)

    def add_link_outflow(self, upstream_reservoir_id,
                         downstream_reservoir_id,
                         conversion_factor=1.):
        self.network.add_link_outflow(upstream_reservoir_id,
                                      downstream_reservoir_id,
                                      conversion_factor)

    def add_link_bypass_shortfall(self, upstream_reservoir_id,
                                  downstream_reservoir_id,
                                  conversion_factor=1.):
        self.network.add_link_bypass_shortfall(upstream_reservoir_id,
                                               downstream_reservoir_id,
                                               conversion_factor)

    def set_alphas(self, reservoir_id,
                   amin=0., amax=1., eps=1e-5):
        self.check_reservoir_id(reservoir_id)
        al = get_alphas(self.nalphas, amin, amax,
                        nreservoirs=1, eps=eps)
        self._alphas[reservoir_id] = al

    def set_coefs_linear(self, reservoir_id, flux_functions):
        self.check_reservoir_id(reservoir_id)

        sf = str(flux_functions)
        if sf in FLUX_FUNCTIONS:
            flux_functions = FLUX_FUNCTIONS[sf]

        nalphas = self.alphas.shape[1]
        nres = self.nreservoirs
        if self._coefs_linear is None:
            nfxi = NFLUXES_INPUTS
            nparams = NPIECEWISE_PARAMS
            self._coefs_linear = np.zeros((nres, nfxi, nalphas - 1, nparams))

        rid = reservoir_id
        ralphas = self.alphas[rid]
        self._coefs_linear[rid] = lin_coefficient_matrix(flux_functions, ralphas)

    def set_Qstars_one_reservoir(self, reservoir_id, Qstars):
        Qstars = np.array(Qstars)
        if Qstars.ndim != 2:
            errmsg = "Expected Qstars of dimension 2."
            raise ValueError(errmsg)

        nfxp = NFLUXES_POTENTIAL
        if Qstars.shape[1] != nfxp:
            errmsg = f"Expected Qstars.shape[1]={nfxp},"\
                     + f" got {Qstars.shape[1]}."
            raise ValueError(errmsg)

        for flux_id in range(nfxp):
            self.set_Qstars_one_flux(reservoir_id, flux_id,
                                     Qstars[:, flux_id])

    def set_Qstars_one_flux(self, reservoir_id, flux_id, Qstars):
        self.check_allocated()

        if reservoir_id < 0 or reservoir_id >= self.nreservoirs:
            errmsg = f"Expected reservoir_id in [0, {self.nreservoirs}[."
            raise ValueError(errmsg)

        nfxp = NFLUXES_POTENTIAL
        if flux_id < 0 or flux_id >= nfxp:
            errmsg = f"Expected flux_id in [0, {nfxp}[."
            raise ValueError(errmsg)

        if np.isscalar(Qstars):
            self._Qstars[:, reservoir_id, flux_id] = Qstars
        else:
            Qstars = np.array(Qstars)
            if len(Qstars) != self.ntimesteps_agg:
                errmsg = f"Expected len(Qstars) to be {nfxp},"\
                         + f" got {Qstars.shape}."
                raise ValueError(errmsg)

            if Qstars.ndim == 1:
                self._Qstars[:, reservoir_id, flux_id] = np.repeat(Qstars,
                                                                   self.nsubsteps)
            else:
                errmsg = "Expected Qstars of dimension 1."
                raise ValueError(errmsg)


    def allocate(self, ntimesteps_agg, variables_specs=None,
                 timestep_agg=1.):
        # Freeze network. Cannot change network after allocation
        self.network.freeze()

        timestep_agg = float(timestep_agg)
        self.timestep_agg = timestep_agg
        self.timestep = timestep_agg / self.nsubsteps
        ntimesteps_agg = int(ntimesteps_agg)
        self.ntimesteps_agg = ntimesteps_agg
        ntimesteps = ntimesteps_agg * self.nsubsteps
        self.ntimesteps = ntimesteps

        nres = self.nreservoirs
        nfxi = NFLUXES_INPUTS
        nfxp = NFLUXES_POTENTIAL
        nfxo = NFLUXES_OUTPUTS

        if variables_specs is None:
            # no derivative variables, i.e. no gradient (pure simulation)
            self.variables_reservoir_id = np.zeros((0), dtype=np.int32)
            self.variables_type_id = np.zeros((0), dtype=np.int32)
            nvariables = 0
        else:
            variables_specs = np.array(variables_specs)
            self.variables_reservoir_id = \
                np.ascontiguousarray(variables_specs[:, 0]).astype(np.int32)
            self.variables_type_id = \
                np.ascontiguousarray(variables_specs[:, 1]).astype(np.int32)
            nvariables = len(variables_specs)

        Qst = np.zeros((ntimesteps, nres, nfxp))
        Qst.fill(np.nan)
        self._Qstars = Qst
        self._dQstars_ext = np.zeros((nvariables, nfxi))
        self._x0 = 0.5 * np.ones(nres)
        self._gammas = np.ones(nres)
        self._x = np.zeros((ntimesteps, nres))
        self._dx = np.zeros((ntimesteps, nres, nvariables))
        self._fluxes = np.zeros((ntimesteps, nres, nfxo))
        self._dfluxes = np.zeros((ntimesteps, nvariables, nres, nfxo))
        self._fluxes_agg = np.zeros((ntimesteps_agg, nres, nfxo))
        self._dfluxes_agg = np.zeros((ntimesteps_agg, nvariables, nres, nfxo))
        self._niter = np.zeros((ntimesteps, nres), dtype=np.int32)

    def clone(self):
        mcl = MultiReservoirModel(self.nreservoirs,
                                  self.nalphas,
                                  self.nsubsteps,
                                  self.errors)
        mcl._network = self.network.clone()

        attrns = [
            "variables_reservoir_id",
            "variables_type_id",
            "_coefs_linear",
            "_flux_scalings",
            "_alphas",
            "_gammas",
            "_Qstars",
            "_x0",
            "_x",
            "_dx",
            "_fluxes",
            "_dfluxes",
            "_niter",
            "timestep",
            "timestep_agg",
            "ntimesteps",
            "ntimesteps_agg",
            "_fluxes_agg",
            "_dfluxes_agg"
            ]
        for attrn in attrns:
            value = getattr(self, attrn)
            if hasattr(value, "copy"):
                value = value.copy()
            setattr(mcl, attrn, value)

        return mcl

    def check_positive_fluxes(self):
        for res in range(self.nreservoirs):
            alphas = self.alphas[res]

            # Do not check demand flux which
            # can oscillate between pos and neg
            for iflux in [0, 2]:
                coefs = self.coefs_linear[res, iflux]
                y = coefs[:, 0] * alphas[:-1] + coefs[:, 1]
                if y.min() < 0:
                    errmsg = f"Negative flux values in reservoir #{res} - flux {iflux}"
                    raise ValueError(errmsg)

    def fix_negative_fluxes(self):
        nalphas = self.nalphas
        y = np.empty(nalphas)
        dy = np.empty(nalphas - 1)
        da = np.empty(nalphas - 1)

        for res in range(self.nreservoirs):
            alphas = self.alphas[res]
            da[:] = np.diff(alphas)

            # Do not check demand flux which
            # can oscillate between pos and neg
            for iflux in [0, 2]:
                coefs = self.coefs_linear[res, iflux]
                y[:-1] = coefs[:, 0] * alphas[:-1] + coefs[:, 1]
                y[-1] = coefs[-1, 0] * alphas[-1] + coefs[-1, 1]

                if y.min() < 0:
                    # Set negative points to 0
                    y[y < 0] = 0.

                    # Recomputes coefficients
                    dy[:] = np.diff(y)
                    coefs[:, 0] = dy / da
                    coefs[:, 1] = y[:-1] - coefs[:, 0] * alphas[:-1]

    def run(self):
        self.check_allocated()

        # Get input mapping variables and weights
        inpm, inpmw = self.get_input_mapping()

        # Correct flux scaling to account for substeps
        # We need this because timestep is Δ/nsubsteps
        # Then we need a correction on the drainage flux
        # to keep the reservoir equation as:
        # dx/dt = Qst1/Γ f1(x) + Qst2/Γ f2(x) -1/Δ f3(x)
        nsub = self.nsubsteps
        if nsub == 1:
            fxs = self.flux_scalings
        else:
            fxs = self._flux_scalings_substeps
            fxs[:] = self.flux_scalings[:]
            fxs[:, 2] *= 1. / self.nsubsteps

        # Run model
        grad_model(alphas=self.alphas,
                   gammas=self.gammas,
                   input_mapping=inpm,
                   input_mapping_weights=inpmw,
                   x0=self.x0,
                   variables_reservoir_id=self.variables_reservoir_id,
                   variables_type_id=self.variables_type_id,
                   Qstars=self._Qstars,
                   coefs_linear=self._coefs_linear,
                   timestep=self.timestep,
                   flux_scalings=fxs,
                   x=self._x,
                   dx=self._dx,
                   fluxes=self._fluxes,
                   dfluxes=self._dfluxes,
                   niter=self._niter,
                   dQstars_ext=self._dQstars_ext,
                   errors=self.errors,
                   enforce_potential_inflow_pos=self._enforce_potential_inflow_pos)

    def aggregate(self):
        if self.fluxes is None or self.dfluxes is None:
            errmsg = "fluxes and dfluxes are none. Please allocate."
            raise ValueError(errmsg)

        nvar = self.nvariables
        nsub = self.nsubsteps
        fx = self._fluxes
        fx_agg = self._fluxes_agg
        dfx = self._dfluxes
        dfx_agg = self._dfluxes_agg

        if nsub > 1:
            c_pyquasoare_grad.grad_aggregate_fluxes(nsub, fx, fx_agg)
            if nvar > 0:
                c_pyquasoare_grad.grad_aggregate_dfluxes(nsub, dfx, dfx_agg)
        else:
            np.copyto(fx_agg, fx)
            if nvar > 0:
                np.copyto(dfx_agg, dfx)

    def plot_fluxes(self, reservoir_id, ax, plot_alphas=True,
                    dx_extrapolation=0.2, npoints=200):
        alphas = self.alphas[reservoir_id]
        coefs = np.zeros((3, len(alphas) - 1, 3))
        coefs[:, :, 1:] = self.coefs_linear[reservoir_id]
        a0, a1 = alphas[[0, -1]]
        xx1 = np.linspace(a0, a1, npoints)
        dx = dx_extrapolation
        xx2 = np.linspace(a0 - dx, a1 + dx, npoints)
        nms = ["Inflow", "Demand", "Drainage"]
        yy = np.empty((len(xx2), 3))
        for fx in range(3):
            nm = nms[fx]
            lab = f"Input flux #{fx} ({nm})"
            yy1 = approx.quad_fun_from_matrix(alphas, coefs[[fx]], xx1)
            # Multiply by flux scaling
            sc = self.flux_scalings[reservoir_id, fx]
            yy1 *= sc

            # plot function
            ax.plot(xx1, yy1, label=lab, lw=2)
            col = ax.get_lines()[-1].get_color()

            # Add extrapolation
            yy2 = sc * approx.quad_fun_from_matrix(alphas, coefs[[fx]], xx2)
            isin = (xx2 > a0) & (xx2 < a1)
            yy[:, fx] = yy2[:, 0].copy()
            yy2[isin] = np.nan
            if dx > 0:
                ax.plot(xx2, yy2, "--", label=f"{lab} - extrapolation",
                        color=col)

            if plot_alphas:
                # Add interpolation points
                y = sc * approx.quad_fun_from_matrix(alphas, coefs[[fx]], alphas)
                ax.plot(alphas, y, "+", color=col)

        return xx2, yy


class MultiReservoirModelParallel:
    def __init__(self, nmodels, nreservoirs,
                 nalphas=10,
                 nsubsteps=1,
                 errors="ignore",
                 enforce_potential_inflow_pos=True):
        nmodels = int(nmodels)
        self.nmodels = nmodels
        self._mresmod = MultiReservoirModel(nreservoirs, nalphas,
                                            nsubsteps, errors,
                                            enforce_potential_inflow_pos)
        self._flux_scalings = np.ones((nmodels, nreservoirs,
                                       NFLUXES_INPUTS))
        self._flux_scalings_substeps = np.ones((nmodels, nreservoirs,
                                                NFLUXES_INPUTS))

        self._gammas = None
        self._Qstars = None
        self._dQstars_ext = None
        self._x0 = None
        self._x = None
        self._dx = None
        self._fluxes = None
        self._dfluxes = None
        self._fluxes_agg = None
        self._dfluxes_agg = None

    def __str__(self):
        txt = "Model description"
        txt += f"\nnmodels irs    : {self.nmodels}"
        txt += f"\nnreservoirs    : {self.nreservoirs}"
        txt += f"\nnalphas        : {self.nalphas}"
        txt += f"\nnsubsteps      : {self.nsubsteps}"
        txt += f"\nntimesteps_agg : {self.ntimesteps_agg}"
        txt += f"\nnvars          : {self.nvariables}"
        txt += f"\ntimestep_agg   : {self.timestep_agg:0.3f}"
        return txt

    def check_allocated(self):
        return self._mresmod.check_allocated()

    @property
    def nreservoirs(self):
        return self._mresmod.nreservoirs

    @property
    def nvariables(self):
        return self._mresmod.nvariables

    @property
    def nsubsteps(self):
        return self._mresmod.nsubsteps

    @property
    def nalphas(self):
        return self._mresmod.nalphas

    @property
    def timestep(self):
        return self._mresmod.timestep

    @property
    def timestep_agg(self):
        return self._mresmod.timestep_agg

    @property
    def enforce_potential_inflow_pos(self):
        return self._mresmod.enforce_potential_inflow_pos

    @property
    def errors(self):
        return self._mresmod.errors

    @property
    def network(self):
        return self._mresmod.network

    @property
    def coefs_linear(self):
        return self._mresmod.coefs_linear

    @property
    def variables_reservoir_id(self):
        return self._mresmod.variables_reservoir_id

    @property
    def variables_type_id(self):
        return self._mresmod.variables_type_id

    @property
    def variables_specs(self):
        return self._mresmod.variables_specs

    @property
    def alphas(self):
        return self._mresmod.alphas

    @property
    def Qstars(self):
        return isnone(self._Qstars, "Qstars")

    @property
    def dQstars_ext(self):
        return self._mresmod.dQstars_ext

    @property
    def x(self):
        return isnone(self._x, "x")

    @property
    def dx(self):
        return isnone(self._dx, "dx")

    @property
    def fluxes(self):
        return isnone(self._fluxes, "fluxes")

    @property
    def dfluxes(self):
        return isnone(self._dfluxes, "dfluxes")

    @property
    def fluxes_agg(self):
        return isnone(self._fluxes_agg, "fluxes_agg")

    @property
    def dfluxes_agg(self):
        return isnone(self._dfluxes_agg, "dfluxes_agg")

    @property
    def niter(self):
        return isnone(self._niter, "gammas")

    @property
    def idx_end_timestep_agg(self):
        return self._mresmod.idx_end_timestep

    @property
    def gammas(self):
        return isnone(self._gammas, "gammas")

    @gammas.setter
    def gammas(self, value):
        nres = self.nreservoirs
        nmod = self.nmodels
        value = np.array(value)
        if value.ndim == 1:
            value = np.repeat(value[None, :], nmod, axis=0)

        if value.shape != (nmod, nres):
            errmsg = f"Expected gammas of dim ({nmod}, {nres})."\
                     + f" Got {value.shape}."
            raise ValueError(errmsg)

        self._gammas = value.astype(np.float64)

    @property
    def x0(self):
        return isnone(self._x0, "x0")

    @x0.setter
    def x0(self, value):
        nx0 = self.nreservoirs * self.nmodels
        if isinstance(value, (float, int)):
            self._x0 = value * np.ones(nx0)
        else:
            value = np.array(value)
            if value.shape != (nx0, ):
                errmsg = f"Expected x0 of dim ({nx0},)."\
                         + f" Got {value.shape}."
                raise ValueError(errmsg)

            self._x0 = value.astype(np.float64)

    @property
    def flux_scalings(self):
        return isnone(self._flux_scalings, "flux_scalings")

    @flux_scalings.setter
    def flux_scalings(self, value):
        nmod = self.nmodels
        nres = self.nreservoirs
        nfxi = NFLUXES_INPUTS
        if isinstance(value, (float, int)):
            self._flux_scalings = value * np.ones((nmod, nres, nfxi))
        else:
            value = np.array(value)
            if value.shape != (nmod, nres, nfxi):
                errmsg = f"Expected flux_scalings of dim ({nmod}, {nres},{nfxi})."\
                         + f" Got {value.shape}."
                raise ValueError(errmsg)

            self._flux_scalings = value.astype(np.float64)

    def get_input_mapping(self):
        return self._mresmod.get_input_mapping()

    def add_link(self, upstream_reservoir_id, upstream_output_flux_id,
             downstream_reservoir_id, downstream_potential_flux_id,
             weight):
        self._mres_mod.add_link(upstream_reservoir_id,
                                upstream_output_flux_id,
                                downstream_reservoir_id,
                                downstream_potential_flux_id,
                                weight)

    def add_link_outflow(self, upstream_reservoir_id,
                     downstream_reservoir_id,
                     conversion_factor=1.):
        self._mresmod.add_link_outflow(upstream_reservoir_id,
                                       downstream_reservoir_id,
                                       conversion_factor)

    def add_link_bypass_shortfall(self, upstream_reservoir_id,
                              downstream_reservoir_id,
                              conversion_factor=1.):
        self._mresmod.add_link_bypass_shortfall(upstream_reservoir_id,
                                                downstream_reservoir_id,
                                                conversion_factor)

    def set_alphas(self, reservoir_id,
               amin=0., amax=1., eps=1e-5):
        self._mresmod.set_alphas(reservoir_id, amin, amax, eps)

    def set_coefs_linear(self, reservoir_id, flux_functions):
        self._mresmod.set_coefs_linear(reservoir_id, flux_functions)

    def set_Qstars_one_reservoir(self, model_id, reservoir_id, Qstars):
        Qstars = np.array(Qstars)
        if Qstars.ndim != 2:
            errmsg = "Expected Qstars of dimension 2."
            raise ValueError(errmsg)

        nfxp = NFLUXES_POTENTIAL
        if Qstars.shape[1] != nfxp:
            errmsg = f"Expected Qstars.shape[1]={nfxp},"\
                     + f" got {Qstars.shape[1]}."
            raise ValueError(errmsg)

        for flux_id in range(nfxp):
            self.set_Qstars_one_flux(model_id, reservoir_id, flux_id,
                                     Qstars[:, flux_id])

    def set_Qstars_one_flux(self, model_id, reservoir_id, flux_id, Qstars):
        self.check_allocated()

        if model_id < 0 or model_id >= self.nmodels:
            errmsg = f"Expected model_id in [0, {self.nmodels}[."
            raise ValueError(errmsg)

        if reservoir_id < 0 or reservoir_id >= self.nreservoirs:
            errmsg = f"Expected reservoir_id in [0, {self.nreservoirs}[."
            raise ValueError(errmsg)

        nfxp = NFLUXES_POTENTIAL
        if flux_id < 0 or flux_id >= nfxp:
            errmsg = f"Expected flux_id in [0, {nfxp}[."
            raise ValueError(errmsg)

        if np.isscalar(Qstars):
            self._Qstars[model_id, :, reservoir_id, flux_id] = Qstars
        else:
            Qstars = np.array(Qstars)
            if Qstars.ndim == 1:
                self._Qstars[model_id, :, reservoir_id, flux_id] = np.repeat(Qstars,
                                                                             self.nsubsteps)
            else:
                errmsg = "Expected Qstars of dimension 1."
                raise ValueError(errmsg)

    def allocate(self, ntimesteps_agg, variables_specs=None,
                 timestep_agg=1.):
        # Dummy allocation of mresmod with a single time step
        mresmod = self._mresmod
        mresmod.allocate(1, variables_specs, timestep_agg)

        nmod = self.nmodels
        nres = self.nreservoirs
        nfxi = NFLUXES_INPUTS
        nfxp = NFLUXES_POTENTIAL
        nfxo = NFLUXES_OUTPUTS

        ntimesteps_agg = int(ntimesteps_agg)
        self.ntimesteps_agg = ntimesteps_agg
        ntimesteps = ntimesteps_agg * self.nsubsteps
        self.ntimesteps = ntimesteps

        nvariables = mresmod.nvariables

        Qst = np.zeros((nmod, ntimesteps, nres, nfxp))
        Qst.fill(np.nan)
        self._Qstars = Qst
        self._dQstars_ext = np.zeros((nvariables, nfxi))
        self._x0 = 0.5 * np.ones((nmod, nres))
        self._gammas = np.ones((nmod, nres))
        self._x = np.zeros((nmod, ntimesteps, nres))
        self._dx = np.zeros((nmod, ntimesteps, nres, nvariables))
        self._fluxes = np.zeros((nmod, ntimesteps, nres, nfxo))
        self._dfluxes = np.zeros((nmod, ntimesteps, nvariables, nres, nfxo))
        self._fluxes_agg = np.zeros((nmod, ntimesteps_agg, nres, nfxo))
        self._dfluxes_agg = np.zeros((nmod, ntimesteps_agg, nvariables, nres, nfxo))
        self._niter = np.zeros((nmod, ntimesteps, nres), dtype=np.int32)

    def clone(self):
        mpc = MultiReservoirModelParallel(self.nmodels,
                                          self.nreservoirs,
                                          self.nalphas,
                                          self.nsubsteps,
                                          self.errors)
        mpc._mresmod = self._mresmod.clone()

        attrns = [
            "_gammas",
            "_Qstars",
            "_flux_scalings",
            "_x0",
            "_x",
            "_dx",
            "_fluxes",
            "_dfluxes",
            "_niter",
            "_fluxes_agg",
            "_dfluxes_agg"
            ]
        for attrn in attrns:
            value = getattr(self, attrn)
            if hasattr(value, "copy"):
                value = value.copy()
            setattr(mpc, attrn, value)

        return mpc

    def check_positive_fluxes(self):
        self._mresmod.check_positive_fluxes()

    def fix_negative_fluxes(self):
        self._mresmod.fix_negative_fluxes()

    def run(self):
        self.check_allocated()

        # Get input mapping variables and weights
        inpm, inpmw = self.get_input_mapping()

        # Correct flux scaling to account for substeps
        # We need this because timestep is Δ/nsubsteps
        # Then we need a correction on the drainage flux
        # to keep the reservoir equation as:
        # dx/dt = Qst1/Γ f1(x) + Qst2/Γ f2(x) -1/Δ f3(x)
        nsub = self.nsubsteps
        if nsub == 1:
            fxs = self._flux_scalings
        else:
            fxs = self._flux_scalings_substeps
            fxs[:] = self._flux_scalings[:]
            fxs[:, :, 2] *= 1. / self.nsubsteps

        # Run model
        grad_model_parallel(alphas=self.alphas,
                            gammas=self.gammas,
                            input_mapping=inpm,
                            input_mapping_weights=inpmw,
                            x0=self.x0,
                            variables_reservoir_id=self.variables_reservoir_id,
                            variables_type_id=self.variables_type_id,
                            Qstars=self._Qstars,
                            coefs_linear=self.coefs_linear,
                            timestep=self.timestep,
                            flux_scalings=fxs,
                            x=self._x,
                            dx=self._dx,
                            fluxes=self._fluxes,
                            dfluxes=self._dfluxes,
                            niter=self._niter,
                            dQstars_ext=self._dQstars_ext,
                            errors=self.errors,
                            enforce_potential_inflow_pos=self.enforce_potential_inflow_pos)

    def aggregate(self):
        self._mresmod.check_allocated()

        nsub = self.nsubsteps
        nvar = self.nvariables

        fx = self._fluxes
        fx_agg = self._fluxes_agg
        dfx = self._dfluxes
        dfx_agg = self._dfluxes_agg

        if nsub > 1:
            c_pyquasoare_grad.grad_aggregate_fluxes_parallel(nsub, fx, fx_agg)
            if nvar > 0:
                c_pyquasoare_grad.grad_aggregate_dfluxes_parallel(nsub, dfx, dfx_agg)
        else:
            np.copyto(fx_agg, fx)
            if nvar > 0:
                np.copyto(dfx_agg, dfx)

    def plot_fluxes(self, reservoir_id, ax, plot_alphas=True,
                    dx_extrapolation=0.2, npoints=200):
        return self._mresmod.plot_fluxes(reservoir_id, ax, plot_alphas,
                                         dx_extrapolation, npoints)
