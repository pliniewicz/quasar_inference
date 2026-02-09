"""
JAX-based One-Zone Synchrotron Self-Compton (SSC) Blazar Simulator
for Simulation-Based Inference (SBI/NPE).

Physics:
  - Homogeneous spherical blob with tangled magnetic field
  - Broken power-law electron distribution
  - Synchrotron emission using Aharonian, Khangulyan & Kelner (2010) approximation
  - SSC via isotropic monochromatic approximation (head-on, Jones 1968 kernel)
  - EBL absorption placeholder (Franceschini+ or Dominguez+ tables)

References:
  - Aharonian, Khangulyan & Kelner (2010) ApJ 709, 1 — synchrotron R(x) approximation
  - Finke, Dermer & Böttcher (2008) ApJ 686, 181 — one-zone SSC formalism
  - Blumenthal & Gould (1970) Rev. Mod. Phys. 42, 237 — Compton scattering

Author: Template for Patryk's SBI blazar project
"""

import jax
import jax.numpy as jnp
from jax import jit, vmap
from functools import partial

# ============================================================================
# Physical constants (CGS)
# ============================================================================
M_E = 9.1094e-28       # electron mass [g]
C = 2.9979e10           # speed of light [cm/s]
E_CHARGE = 4.8032e-10   # electron charge [esu]
SIGMA_T = 6.6524e-25    # Thomson cross-section [cm^2]
H_PLANCK = 6.6261e-27   # Planck constant [erg s]
K_BOLTZ = 1.3807e-16    # Boltzmann constant [erg/K]
MEC2 = M_E * C**2       # electron rest energy [erg]
MEC2_EV = 0.51099895e6  # electron rest energy [eV]
RE = E_CHARGE**2 / (M_E * C**2)  # classical electron radius [cm]

# Synchrotron characteristic frequency prefactor: nu_c = (3/2) * (eB)/(2*pi*m_e*c) * gamma^2
NU_C_PREFACTOR = 3.0 * E_CHARGE / (4.0 * jnp.pi * M_E * C)

# Synchrotron power prefactor: P_syn = (4/3) * sigma_T * c * (B^2/8pi) * gamma^2
P_SYN_PREFACTOR = 4.0 / 3.0 * SIGMA_T * C

# Synchrotron emissivity prefactor
J_SYN_PREFACTOR = jnp.sqrt(3.0) * E_CHARGE**3 / (4.0 * jnp.pi * M_E * C**2)


# ============================================================================
# Synchrotron R(x) — Aharonian, Khangulyan & Kelner (2010) approximation
# ============================================================================
@jit
def synchrotron_R_approx(x):
    """
    Approximation to the synchrotron function R(x) = x * integral from x to inf K_{5/3}(t) dt,
    where x = nu / nu_c. This is the single-electron synchrotron power in dimensionless form.
    
    Uses the Aharonian, Khangulyan & Kelner (2010) Eq. (D7) rational approximation.
    Accurate to better than 0.5% for all x > 0.
    
    Parameters
    ----------
    x : array_like
        Dimensionless frequency ratio nu/nu_c.
    
    Returns
    -------
    R : array_like
        Synchrotron function value.
    """
    # Eq. D7 from Aharonian+ 2010
    # R(x) ≈ 1.808 * x^{1/3} / sqrt(1 + 3.4 * x^{2/3}) 
    #         * (1 + 2.210 * x^{2/3} + 0.347 * x^{4/3}) / (1 + 1.353 * x^{2/3} + 0.217 * x^{4/3})
    #         * exp(-x)
    
    x_safe = jnp.clip(x, 1e-30, 500.0)  # avoid overflow in exp and underflow in powers
    
    x_13 = jnp.power(x_safe, 1.0 / 3.0)
    x_23 = x_13 * x_13
    x_43 = x_23 * x_23
    
    term1 = 1.808 * x_13 / jnp.sqrt(1.0 + 3.4 * x_23)
    term2 = (1.0 + 2.210 * x_23 + 0.347 * x_43) / (1.0 + 1.353 * x_23 + 0.217 * x_43)
    
    return term1 * term2 * jnp.exp(-x_safe)


# ============================================================================
# Electron distribution: broken power law
# ============================================================================
@jit
def broken_powerlaw(gamma, K_e, gamma_min, gamma_break, gamma_max, p1, p2):
    """
    Broken power-law electron distribution N(gamma) [cm^{-3}].
    
    N(gamma) = K_e * gamma^{-p1}                     for gamma_min <= gamma <= gamma_break
             = K_e * gamma_break^{p2-p1} * gamma^{-p2} for gamma_break < gamma <= gamma_max
             = 0 otherwise
    
    Parameters
    ----------
    gamma : array_like       — Lorentz factors
    K_e : float              — normalization [cm^{-3}]
    gamma_min : float        — minimum Lorentz factor
    gamma_break : float      — break Lorentz factor
    gamma_max : float        — maximum Lorentz factor
    p1 : float               — spectral index below break
    p2 : float               — spectral index above break
    
    Returns
    -------
    N : array_like           — differential number density dN/dgamma [cm^{-3}]
    """
    # Continuity at gamma_break: K_e * gamma_break^{-p1} = K_e * gamma_break^{p2-p1} * gamma_break^{-p2}
    # This is automatically satisfied.
    
    low = K_e * jnp.power(gamma, -p1)
    high = K_e * jnp.power(gamma_break, p2 - p1) * jnp.power(gamma, -p2)
    
    N = jnp.where(gamma <= gamma_break, low, high)
    N = jnp.where((gamma >= gamma_min) & (gamma <= gamma_max), N, 0.0)
    
    return N


# ============================================================================
# Synchrotron emissivity and luminosity
# ============================================================================
@jit
def synchrotron_emissivity(nu, B, K_e, gamma_min, gamma_break, gamma_max, p1, p2,
                           n_gamma=200):
    """
    Compute synchrotron emissivity j_nu [erg s^{-1} cm^{-3} Hz^{-1} sr^{-1}]
    by numerical integration over the electron distribution.
    
    j_nu = (1/4pi) * integral N(gamma) * P_single(nu, gamma) dgamma
    
    where P_single is the single-electron synchrotron power per unit frequency.
    
    Parameters
    ----------
    nu : float               — observed frequency [Hz]
    B : float                — magnetic field strength [G]
    K_e, gamma_min, ..., p2  — electron distribution parameters
    n_gamma : int            — number of integration points
    
    Returns
    -------
    j_nu : float             — emissivity [erg s^{-1} cm^{-3} Hz^{-1} sr^{-1}]
    """
    # Integration grid in log-space
    log_gamma = jnp.linspace(jnp.log10(gamma_min), jnp.log10(gamma_max), n_gamma)
    gamma = jnp.power(10.0, log_gamma)
    
    # Electron distribution
    N_gamma = broken_powerlaw(gamma, K_e, gamma_min, gamma_break, gamma_max, p1, p2)
    
    # Characteristic frequency for each gamma
    nu_c = NU_C_PREFACTOR * B * gamma**2  # [Hz]
    
    # Dimensionless frequency
    x = nu / nu_c
    
    # Single-electron synchrotron power per Hz (averaged over pitch angle)
    # P_nu = (sqrt(3) * e^3 * B) / (m_e * c^2) * R(x)
    P_nu = J_SYN_PREFACTOR * B * synchrotron_R_approx(x)
    
    # Integrand: N(gamma) * P_nu(nu, gamma) * gamma * ln(10) [for log-space integration]
    integrand = N_gamma * P_nu * gamma * jnp.log(10.0)
    
    # Trapezoidal integration in log(gamma)
    d_log_gamma = log_gamma[1] - log_gamma[0]
    j_nu = jnp.trapezoid(integrand, dx=d_log_gamma) / (4.0 * jnp.pi)
    
    return j_nu


@jit 
def synchrotron_sed(nu_grid, B, K_e, gamma_min, gamma_break, gamma_max, p1, p2, 
                    R_blob, delta, z, d_L):
    """
    Compute observed synchrotron nu*F_nu SED [erg s^{-1} cm^{-2}].
    
    Assumes optically thin emission from a homogeneous sphere.
    
    Parameters
    ----------
    nu_grid : array       — observer-frame frequency grid [Hz]
    B : float             — magnetic field [G]
    K_e : float           — electron normalization [cm^{-3}]
    gamma_min : float     — min Lorentz factor
    gamma_break : float   — break Lorentz factor 
    gamma_max : float     — max Lorentz factor
    p1, p2 : float        — spectral indices
    R_blob : float        — blob radius [cm]
    delta : float         — Doppler factor
    z : float             — redshift
    d_L : float           — luminosity distance [cm]
    
    Returns
    -------
    nu_Fnu : array        — observed nu*F_nu [erg s^{-1} cm^{-2}]
    """
    # Comoving frequencies
    nu_prime = nu_grid * (1.0 + z) / delta
    
    # Compute emissivity at each comoving frequency
    # vmap over the frequency grid
    compute_j = lambda nu: synchrotron_emissivity(
        nu, B, K_e, gamma_min, gamma_break, gamma_max, p1, p2
    )
    j_nu_prime = vmap(compute_j)(nu_prime)
    
    # Comoving volume (sphere)
    V = (4.0 / 3.0) * jnp.pi * R_blob**3
    
    # Comoving luminosity per Hz
    L_nu_prime = 4.0 * jnp.pi * j_nu_prime * V
    
    # Observed flux density: F_nu = delta^3 * (1+z) * L_nu' / (4*pi*d_L^2)
    # (for a discrete blob; the delta^3 accounts for time compression and solid angle)
    F_nu = delta**3 * (1.0 + z) * L_nu_prime / (4.0 * jnp.pi * d_L**2)
    
    # nu * F_nu
    nu_Fnu = nu_grid * F_nu
    
    return nu_Fnu


# ============================================================================
# SSC: Inverse Compton on synchrotron photons
# ============================================================================
@jit
def synchrotron_photon_density(nu_syn_grid, j_nu_syn, R_blob):
    """
    Approximate isotropic synchrotron photon energy density in the blob.
    
    u_ph(nu) ≈ (4*pi/c) * j_nu * R_blob * tau_factor
    
    where tau_factor ~ 3/4 for a uniform sphere (effective path length).
    
    Parameters
    ----------
    nu_syn_grid : array   — frequency grid [Hz]
    j_nu_syn : array      — synchrotron emissivities [erg s^{-1} cm^{-3} Hz^{-1} sr^{-1}]
    R_blob : float        — blob radius [cm]
    
    Returns
    -------
    n_ph : array          — photon number density dn/dnu [cm^{-3} Hz^{-1}]
    """
    # Energy density per Hz: u_nu = (4*pi/c) * j_nu * (3/4) * R_blob
    u_nu = (4.0 * jnp.pi / C) * j_nu_syn * 0.75 * R_blob
    
    # Photon number density: n_ph = u_nu / (h*nu)
    n_ph = u_nu / (H_PLANCK * nu_syn_grid)
    
    return n_ph


@jit
def compton_kernel_thomson(nu_s, nu_0, gamma):
    """
    Thomson-regime Compton scattering kernel.
    
    For isotropic seed photons scattered by an electron of Lorentz factor gamma:
    the scattered photon frequency is approximately nu_s ~ (4/3) * gamma^2 * nu_0
    (monochromatic approximation in Thomson limit).
    
    A more accurate Jones (1968) kernel can replace this later.
    Here we use a delta-function approximation for speed.
    
    Returns the approximate cross-section-weighted redistribution.
    """
    # For the delta-function approximation, the scattered spectrum is just
    # the seed photon spectrum boosted by ~ (4/3)*gamma^2
    # This is a placeholder -- upgrade to full Klein-Nishina later
    nu_scattered = (4.0 / 3.0) * gamma**2 * nu_0
    return nu_scattered


@jit
def ssc_sed_approximate(nu_grid, B, K_e, gamma_min, gamma_break, gamma_max, p1, p2,
                        R_blob, delta, z, d_L, n_gamma=100, n_nu_seed=80):
    """
    Compute SSC nu*F_nu using the monochromatic Thomson approximation.
    
    This is a "zeroth-order" SSC that captures the right peak position and
    normalization to ~factor 2. For production work, replace with the full
    Jones (1968) Compton kernel or Blumenthal & Gould integral.
    
    The idea:
    1. Compute synchrotron emissivity on a coarse internal frequency grid.
    2. Estimate photon field inside the blob.
    3. For each electron energy and seed frequency, compute scattered frequency.
    4. Accumulate into the output frequency grid.
    
    Parameters
    ----------
    Same as synchrotron_sed, plus n_nu_seed for seed photon grid resolution.
    
    Returns
    -------
    nu_Fnu_ssc : array — observed SSC nu*F_nu [erg s^{-1} cm^{-2}]
    """
    # --- Step 1: Synchrotron photon field in the comoving frame ---
    log_nu_seed = jnp.linspace(8.0, 22.0, n_nu_seed)  # comoving freq grid
    nu_seed = jnp.power(10.0, log_nu_seed)
    
    # Emissivity at each seed frequency
    compute_j = lambda nu: synchrotron_emissivity(
        nu, B, K_e, gamma_min, gamma_break, gamma_max, p1, p2, n_gamma=100
    )
    j_syn = vmap(compute_j)(nu_seed)
    
    # Photon number density
    n_ph = synchrotron_photon_density(nu_seed, j_syn, R_blob)
    
    # --- Step 2: Electron grid ---
    log_gamma = jnp.linspace(jnp.log10(gamma_min), jnp.log10(gamma_max), n_gamma)
    gamma = jnp.power(10.0, log_gamma)
    N_gamma = broken_powerlaw(gamma, K_e, gamma_min, gamma_break, gamma_max, p1, p2)
    
    # --- Step 3: SSC power via monochromatic Thomson approximation ---
    # For each (gamma, nu_0) pair, scattered freq = (4/3)*gamma^2*nu_0
    # Power per electron: dP/dt = (4/3)*sigma_T*c*gamma^2 * u_ph
    # Spectrally: P_nu_s = sigma_T * c * n_ph(nu_0) * (4/3)*gamma^2 * h*nu_0
    #             but mapped to nu_s = (4/3)*gamma^2*nu_0
    
    # Total SSC emissivity approach: 
    # j_ssc(nu_s) = (1/4pi) * integral dgamma integral dnu_0 
    #               N(gamma) * sigma_T * c * n_ph(nu_0) * h*nu_0 * delta(nu_s - (4/3)*gamma^2*nu_0)
    
    # With the delta function, for a given nu_s:
    # j_ssc(nu_s) = (1/4pi) * integral dgamma N(gamma) * sigma_T * c 
    #               * n_ph(nu_s / ((4/3)*gamma^2)) * h * nu_s / ((4/3)*gamma^2)
    #               * 1 / ((4/3)*gamma^2)
    
    # Comoving output frequencies
    nu_prime_out = nu_grid * (1.0 + z) / delta
    
    def ssc_emissivity_at_nu(nu_s):
        """SSC emissivity at scattered frequency nu_s [comoving]."""
        # For each gamma, the required seed frequency
        nu_0_required = nu_s / ((4.0 / 3.0) * gamma**2)
        
        # Interpolate photon density at required seed frequencies
        # Use log-space interpolation
        log_nu_0 = jnp.log10(jnp.clip(nu_0_required, 1e6, 1e24))
        n_ph_interp = jnp.interp(log_nu_0, log_nu_seed, jnp.log10(jnp.clip(n_ph, 1e-100, None)))
        n_ph_interp = jnp.power(10.0, n_ph_interp)
        
        # Zero out where seed frequency is outside the synchrotron range
        n_ph_interp = jnp.where(
            (nu_0_required >= nu_seed[0]) & (nu_0_required <= nu_seed[-1]),
            n_ph_interp, 0.0
        )
        
        # Integrand
        jacobian = 1.0 / ((4.0 / 3.0) * gamma**2)
        integrand = (N_gamma * SIGMA_T * C * n_ph_interp 
                     * H_PLANCK * nu_0_required * jacobian 
                     * gamma * jnp.log(10.0))  # log-space integration factor
        
        d_log_gamma = log_gamma[1] - log_gamma[0]
        j_ssc = jnp.trapezoid(integrand, dx=d_log_gamma) / (4.0 * jnp.pi)
        
        return j_ssc
    
    # Compute SSC emissivity at all output frequencies
    j_ssc_all = vmap(ssc_emissivity_at_nu)(nu_prime_out)
    
    # --- Step 4: Observed flux ---
    V = (4.0 / 3.0) * jnp.pi * R_blob**3
    L_nu_prime = 4.0 * jnp.pi * j_ssc_all * V
    F_nu = delta**3 * (1.0 + z) * L_nu_prime / (4.0 * jnp.pi * d_L**2)
    nu_Fnu_ssc = nu_grid * F_nu
    
    return nu_Fnu_ssc


# ============================================================================
# Full SED: synchrotron + SSC
# ============================================================================
@jit
def compute_sed(theta, nu_grid, z, d_L):
    """
    Compute the full one-zone SSC SED given physical parameters.
    
    This is the SIMULATOR function for SBI.
    
    Parameters
    ----------
    theta : array of shape (9,)
        Physical parameters in LOG-SPACE (except indices):
        [log10(B/G), log10(K_e/cm^-3), log10(gamma_min), log10(gamma_break),
         log10(gamma_max), p1, p2, log10(R_blob/cm), log10(delta)]
    nu_grid : array
        Observer-frame frequency grid [Hz]
    z : float
        Source redshift
    d_L : float
        Luminosity distance [cm]
    
    Returns
    -------
    log_nu_Fnu : array
        log10 of total nu*F_nu [erg s^{-1} cm^{-2}] at each grid frequency
    """
    # Unpack parameters (most in log-space for better prior sampling)
    log_B, log_K_e, log_gmin, log_gbreak, log_gmax, p1, p2, log_R, log_delta = theta
    
    B = jnp.power(10.0, log_B)
    K_e = jnp.power(10.0, log_K_e)
    gamma_min = jnp.power(10.0, log_gmin)
    gamma_break = jnp.power(10.0, log_gbreak)
    gamma_max = jnp.power(10.0, log_gmax)
    R_blob = jnp.power(10.0, log_R)
    delta_D = jnp.power(10.0, log_delta)
    
    # Synchrotron component
    nu_Fnu_syn = synchrotron_sed(
        nu_grid, B, K_e, gamma_min, gamma_break, gamma_max, p1, p2,
        R_blob, delta_D, z, d_L
    )
    
    # SSC component
    nu_Fnu_ssc = ssc_sed_approximate(
        nu_grid, B, K_e, gamma_min, gamma_break, gamma_max, p1, p2,
        R_blob, delta_D, z, d_L
    )
    
    # Total
    nu_Fnu_total = nu_Fnu_syn + nu_Fnu_ssc
    
    # Return in log-space (more natural for NPE)
    log_nu_Fnu = jnp.log10(jnp.clip(nu_Fnu_total, 1e-30, None))
    
    return log_nu_Fnu


# ============================================================================
# Batched simulator for SBI training bank generation
# ============================================================================
# vmap over parameter vectors — this is where JAX really shines
# Each call processes one parameter vector; vmap parallelizes across the batch
_compute_sed_batch = vmap(compute_sed, in_axes=(0, None, None, None))

@jit
def compute_sed_batch(theta_batch, nu_grid, z, d_L):
    """
    Compute SEDs for a batch of parameter vectors.
    
    Parameters
    ----------
    theta_batch : array of shape (N_batch, 9)
    nu_grid : array of shape (N_freq,)
    z : float
    d_L : float
    
    Returns
    -------
    log_nu_Fnu_batch : array of shape (N_batch, N_freq)
    """
    return _compute_sed_batch(theta_batch, nu_grid, z, d_L)
