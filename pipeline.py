"""
SBI Pipeline for One-Zone SSC Blazar Model
===========================================

Wraps the JAX simulator with the `sbi` package for Neural Posterior Estimation.
Handles:
  - Prior definition
  - Simulation bank generation (with random masking for missing data)
  - NPE training
  - Inference on real data
  - Validation diagnostics

Usage:
  1. Generate training bank: `python pipeline.py generate --n_sims 100000`
  2. Train NPE:             `python pipeline.py train --bank_path sims.h5`
  3. Infer:                 `python pipeline.py infer --source mrk421`
"""

import numpy as np
import torch
import h5py
import time
from pathlib import Path

# SBI imports
from sbi.inference import NPE 
from sbi.utils import BoxUniform

# JAX simulator
import jax
import jax.numpy as jnp

from simulator import compute_sed, compute_sed_batch

# ============================================================================
# Source catalog — known sources with redshifts
# ============================================================================
SOURCES = {
    "mrk421": {"z": 0.031, "d_L_cm": 4.1e26},   # ~134 Mpc
    "mrk501": {"z": 0.034, "d_L_cm": 4.5e26},
    "pks2155": {"z": 0.116, "d_L_cm": 1.6e27},
    "3c273":  {"z": 0.158, "d_L_cm": 2.3e27},
}


# ============================================================================
# Frequency grid definition
# ============================================================================
def make_frequency_grid(n_bins=30):
    """
    Create a fixed log-spaced frequency grid from radio to VHE gamma rays.
    
    Returns
    -------
    nu_grid : array of shape (n_bins,) — frequencies in Hz
    log_nu_grid : array — log10(nu/Hz) values
    band_labels : list of str — approximate band labels for each bin
    """
    log_nu_grid = np.linspace(9.0, 27.5, n_bins)  # log10(Hz): 1 GHz to ~30 TeV
    nu_grid = 10.0**log_nu_grid
    
    # Rough band labels for reference
    band_labels = []
    for lnu in log_nu_grid:
        if lnu < 11:
            band_labels.append("radio")
        elif lnu < 13:
            band_labels.append("mm/sub-mm")
        elif lnu < 14.5:
            band_labels.append("IR")
        elif lnu < 15.2:
            band_labels.append("optical")
        elif lnu < 16:
            band_labels.append("UV")
        elif lnu < 18.5:
            band_labels.append("X-ray")
        elif lnu < 22:
            band_labels.append("HE γ")
        else:
            band_labels.append("VHE γ")
    
    return nu_grid, log_nu_grid, band_labels


# ============================================================================
# Prior definition
# ============================================================================
def make_prior():
    """
    Define the prior over the 9 SSC blob parameters.
    
    All parameters are uniform in the ranges shown. Most physical parameters
    are sampled in log-space for better coverage.
    
    Parameter order:
    0: log10(B/G)          — magnetic field
    1: log10(K_e/cm^-3)    — electron normalization
    2: log10(gamma_min)    — minimum Lorentz factor
    3: log10(gamma_break)  — break Lorentz factor
    4: log10(gamma_max)    — maximum Lorentz factor
    5: p1                  — low-energy spectral index
    6: p2                  — high-energy spectral index
    7: log10(R_blob/cm)    — blob radius
    8: log10(delta)        — Doppler factor
    
    Returns
    -------
    prior : sbi BoxUniform prior
    param_names : list of str
    """
    # These ranges are physically motivated for HBL blazars (Mrk 421-like)
    # Adjust for FSRQ/LBL sources as needed.
    low = torch.tensor([
        -2.0,    # log10(B): 0.01 G
        -1.0,    # log10(K_e): 0.1 cm^-3
        1.0,     # log10(gamma_min): 10
        3.0,     # log10(gamma_break): 10^3
        4.5,     # log10(gamma_max): 3×10^4
        1.5,     # p1: 1.5
        2.5,     # p2: 2.5
        14.5,    # log10(R): 3×10^14 cm
        0.3,     # log10(delta): ~2
    ])
    
    high = torch.tensor([
        1.0,     # log10(B): 10 G
        5.0,     # log10(K_e): 10^5 cm^-3
        3.0,     # log10(gamma_min): 10^3
        5.5,     # log10(gamma_break): 3×10^5
        7.0,     # log10(gamma_max): 10^7
        3.0,     # p1: 3.0
        5.0,     # p2: 5.0
        17.0,    # log10(R): 10^17 cm
        2.0,     # log10(delta): 100
    ])
    
    param_names = [
        r"$\log_{10} B$",
        r"$\log_{10} K_e$",
        r"$\log_{10} \gamma_{\min}$",
        r"$\log_{10} \gamma_{\rm break}$",
        r"$\log_{10} \gamma_{\max}$",
        r"$p_1$",
        r"$p_2$",
        r"$\log_{10} R$",
        r"$\log_{10} \delta$",
    ]
    
    prior = BoxUniform(low=low, high=high)
    
    return prior, param_names


# ============================================================================
# Enforcing physical constraints on sampled parameters
# ============================================================================
def enforce_constraints(theta_batch):
    """
    Reject/resample parameter combinations that violate physical ordering:
      gamma_min < gamma_break < gamma_max
      p2 > p1 (steeper above the break)
    
    Parameters
    ----------
    theta_batch : np.ndarray of shape (N, 9)
    
    Returns
    -------
    valid_mask : np.ndarray of shape (N,) — boolean mask of valid samples
    """
    log_gmin = theta_batch[:, 2]
    log_gbreak = theta_batch[:, 3]
    log_gmax = theta_batch[:, 4]
    p1 = theta_batch[:, 5]
    p2 = theta_batch[:, 6]
    
    valid = (
        (log_gmin < log_gbreak) & 
        (log_gbreak < log_gmax) &
        (p2 > p1)
    )
    
    return valid


# ============================================================================
# Simulation bank generation
# ============================================================================
def generate_simulation_bank(
    n_sims: int,
    source_name: str = "mrk421",
    n_freq: int = 30,
    mask_frac_range: tuple = (0.3, 0.7),
    noise_log_sigma: float = 0.15,
    batch_size: int = 1000,
    output_path: str = "sims.h5",
    seed: int = 42,
):
    """
    Generate a bank of (theta, x) pairs for NPE training.
    
    For each parameter vector:
    1. Compute the clean SED on the fixed frequency grid.
    2. Add log-normal noise (simulating measurement uncertainty).
    3. Randomly mask a fraction of bins (simulating incomplete observations).
    4. Store the noisy, masked SED + the mask vector.
    
    Parameters
    ----------
    n_sims : int              — number of simulations
    source_name : str         — source key for redshift/distance
    n_freq : int              — frequency grid bins
    mask_frac_range : tuple   — (min, max) fraction of bins to mask
    noise_log_sigma : float   — Gaussian noise sigma in log10(nu*F_nu) space
    batch_size : int          — JAX batch size for GPU memory management
    output_path : str         — HDF5 output path
    seed : int                — random seed
    """
    source = SOURCES[source_name]
    z = source["z"]
    d_L = source["d_L_cm"]
    
    nu_grid, log_nu_grid, _ = make_frequency_grid(n_freq)
    nu_grid_jax = jnp.array(nu_grid)
    
    prior, _ = make_prior()
    rng = np.random.default_rng(seed)
    
    # Preallocate output arrays
    all_theta = np.zeros((n_sims, 9), dtype=np.float32)
    all_x = np.zeros((n_sims, 2 * n_freq), dtype=np.float32)  # [fluxes, mask]
    
    n_generated = 0
    n_attempted = 0
    
    print(f"Generating {n_sims} simulations for {source_name} (z={z})...")
    t_start = time.time()
    
    while n_generated < n_sims:
        # Sample from prior (oversample to account for constraint rejection)
        n_needed = min(batch_size * 2, (n_sims - n_generated) * 2)
        theta_candidates = prior.sample((n_needed,)).numpy()
        
        # Enforce physical constraints
        valid = enforce_constraints(theta_candidates)
        theta_valid = theta_candidates[valid]
        
        if len(theta_valid) == 0:
            continue
        
        # Trim to what we need
        n_use = min(len(theta_valid), n_sims - n_generated, batch_size)
        theta_batch = theta_valid[:n_use]
        
        # Compute SEDs via JAX (batched)
        theta_jax = jnp.array(theta_batch)
        try:
            log_sed_batch = compute_sed_batch(theta_jax, nu_grid_jax, z, d_L)
            log_sed_np = np.array(log_sed_batch)
        except Exception as e:
            print(f"  Warning: batch failed ({e}), skipping...")
            continue
        
        # Check for NaN/Inf
        finite_mask = np.all(np.isfinite(log_sed_np), axis=1)
        theta_batch = theta_batch[finite_mask]
        log_sed_np = log_sed_np[finite_mask]
        n_valid = len(theta_batch)
        
        if n_valid == 0:
            continue
        
        # Add noise in log-space
        # Vary noise level per band to be more realistic:
        # radio: smaller errors, VHE: larger errors
        band_sigma = np.ones(n_freq) * noise_log_sigma
        band_sigma[log_nu_grid > 22] *= 2.0   # VHE: larger uncertainties
        band_sigma[log_nu_grid > 25] *= 3.0   # highest energies: even larger
        
        noise = rng.normal(0, band_sigma, size=(n_valid, n_freq))
        log_sed_noisy = log_sed_np + noise
        
        # Random masking
        masks = np.ones((n_valid, n_freq), dtype=np.float32)
        for i in range(n_valid):
            frac = rng.uniform(*mask_frac_range)
            n_mask = int(frac * n_freq)
            mask_idx = rng.choice(n_freq, size=n_mask, replace=False)
            masks[i, mask_idx] = 0.0
            # Set masked flux values to a sentinel
            log_sed_noisy[i, mask_idx] = 0.0
        
        # Concatenate: x = [noisy_log_fluxes, mask]
        x_batch = np.concatenate([log_sed_noisy, masks], axis=1).astype(np.float32)
        
        # Store
        idx_start = n_generated
        idx_end = n_generated + n_valid
        all_theta[idx_start:idx_end] = theta_batch[:n_valid]
        all_x[idx_start:idx_end] = x_batch[:n_valid]
        
        n_generated += n_valid
        n_attempted += n_use
        
        if n_generated % 5000 == 0:
            elapsed = time.time() - t_start
            rate = n_generated / elapsed
            print(f"  {n_generated}/{n_sims} ({rate:.0f} sims/s)")
    
    elapsed = time.time() - t_start
    print(f"Done: {n_generated} simulations in {elapsed:.1f}s ({n_generated/elapsed:.0f} sims/s)")
    
    # Save to HDF5
    with h5py.File(output_path, "w") as f:
        f.create_dataset("theta", data=all_theta[:n_sims])
        f.create_dataset("x", data=all_x[:n_sims])
        f.create_dataset("log_nu_grid", data=log_nu_grid)
        f.attrs["source"] = source_name
        f.attrs["z"] = z
        f.attrs["d_L_cm"] = d_L
        f.attrs["n_freq"] = n_freq
        f.attrs["noise_log_sigma"] = noise_log_sigma
    
    print(f"Saved to {output_path}")


# ============================================================================
# NPE Training
# ============================================================================
def train_npe(
    bank_path: str = "sims.h5",
    model_path: str = "npe_model.pt",
    training_fraction: float = 0.9,
    n_transforms: int = 5,       # normalizing flow depth
    hidden_features: int = 128,  # hidden layer size
    training_batch_size: int = 256,
    max_epochs: int = 200,
    stop_after_epochs: int = 20,  # early stopping patience
):
    """
    Train NPE on pre-generated simulation bank.
    
    Parameters
    ----------
    bank_path : str        — path to HDF5 simulation bank
    model_path : str       — where to save trained model
    training_fraction : float — train/val split
    n_transforms : int     — number of flow transforms (depth)
    hidden_features : int  — hidden layer width  
    training_batch_size : int
    max_epochs : int
    stop_after_epochs : int — early stopping patience
    """
    # Load simulation bank
    print(f"Loading simulation bank from {bank_path}...")
    with h5py.File(bank_path, "r") as f:
        theta = torch.tensor(np.array(f["theta"]), dtype=torch.float32)
        x = torch.tensor(np.array(f["x"]), dtype=torch.float32)
        print(f"  Loaded {len(theta)} simulations, theta dim={theta.shape[1]}, x dim={x.shape[1]}")
    
    # Set up prior (needed by sbi for the posterior object)
    prior, param_names = make_prior()
    
    # Initialize NPE
    # The neural_net argument controls the normalizing flow architecture.
    # Default is a neural spline flow, which works well for ~10 parameters.
    inference = NPE(prior=prior)
    
    # Append simulations
    inference.append_simulations(theta, x)
    
    # Train
    print("Training NPE...")
    t_start = time.time()
    
    density_estimator = inference.train(
        training_batch_size=training_batch_size,
        max_num_epochs=max_epochs,
        stop_after_epochs=stop_after_epochs,
        show_train_summary=True,
    )
    
    elapsed = time.time() - t_start
    print(f"Training completed in {elapsed:.1f}s")
    
    # Build posterior object
    posterior = inference.build_posterior(density_estimator)
    
    # Save
    torch.save({
        "posterior": posterior,
        "density_estimator_state": density_estimator.state_dict(),
        "param_names": param_names,
    }, model_path)
    
    print(f"Model saved to {model_path}")
    
    return posterior, param_names


# ============================================================================
# Inference on real data
# ============================================================================
def prepare_observation(data_points, n_freq=30):
    """
    Convert real observational data into the fixed-grid format expected by NPE.
    
    Parameters
    ----------
    data_points : list of dicts, each with:
        - 'log_nu': log10(frequency/Hz)
        - 'log_nuFnu': log10(nu*F_nu / [erg/s/cm^2])
        - 'log_nuFnu_err': uncertainty in log10(nu*F_nu)
        - 'is_upper_limit': bool (optional)
    n_freq : int — grid size (must match training)
    
    Returns
    -------
    x_obs : torch.Tensor of shape (2*n_freq,) — [fluxes, mask]
    """
    _, log_nu_grid, _ = make_frequency_grid(n_freq)
    
    fluxes = np.zeros(n_freq, dtype=np.float32)
    mask = np.zeros(n_freq, dtype=np.float32)
    
    for dp in data_points:
        # Find nearest grid bin
        idx = np.argmin(np.abs(log_nu_grid - dp['log_nu']))
        
        # If this is an upper limit, we could handle it specially,
        # but for now treat it as a detection with large uncertainty
        if dp.get('is_upper_limit', False):
            # Option: skip upper limits for initial implementation
            continue
        
        fluxes[idx] = dp['log_nuFnu']
        mask[idx] = 1.0
    
    x_obs = torch.tensor(np.concatenate([fluxes, mask]), dtype=torch.float32)
    
    return x_obs


def infer_posterior(
    x_obs: torch.Tensor,
    model_path: str = "npe_model.pt",
    n_samples: int = 10000,
):
    """
    Sample from the posterior given an observation.
    
    Parameters
    ----------
    x_obs : torch.Tensor — observation vector (from prepare_observation)
    model_path : str     — path to trained NPE model
    n_samples : int      — number of posterior samples
    
    Returns
    -------
    samples : np.ndarray of shape (n_samples, 9) — posterior samples
    param_names : list of str
    """
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    posterior = checkpoint["posterior"]
    param_names = checkpoint["param_names"]
    
    print(f"Sampling {n_samples} posterior samples...")
    t_start = time.time()
    samples = posterior.sample((n_samples,), x=x_obs)
    elapsed = time.time() - t_start
    print(f"  Done in {elapsed:.2f}s")
    
    return samples.numpy(), param_names


# ============================================================================
# Validation: Simulation-Based Calibration (SBC)
# ============================================================================
def run_sbc(posterior, prior, simulator_fn, n_sbc=1000, n_posterior_samples=1000):
    """
    Run Simulation-Based Calibration to check posterior coverage.
    
    For each SBC trial:
    1. Sample theta* ~ prior
    2. Simulate x* ~ simulator(theta*)
    3. Sample {theta_i} ~ posterior(.|x*)
    4. Compute rank of theta* among {theta_i} for each parameter
    
    If the posterior is well-calibrated, ranks should be uniformly distributed.
    
    Parameters
    ----------
    posterior : sbi posterior object
    prior : sbi prior
    simulator_fn : callable(theta) -> x
    n_sbc : int — number of SBC trials
    n_posterior_samples : int — posterior samples per trial
    
    Returns
    -------
    ranks : np.ndarray of shape (n_sbc, n_params)
    """
    ranks = []
    
    for i in range(n_sbc):
        if i % 100 == 0:
            print(f"  SBC trial {i}/{n_sbc}")
        
        # Draw ground truth
        theta_star = prior.sample((1,))
        
        # Simulate observation
        x_star = simulator_fn(theta_star.squeeze())
        
        # Get posterior samples
        samples = posterior.sample((n_posterior_samples,), x=x_star)
        
        # Compute ranks (how many posterior samples are less than truth)
        rank = (samples < theta_star).sum(dim=0).numpy()
        ranks.append(rank)
    
    return np.array(ranks)


# ============================================================================
# Example: Mrk 421 multiwavelength data (representative fluxes)
# ============================================================================
def get_mrk421_example_data():
    """
    Return example Mrk 421 SED data points for testing.
    
    These are approximate representative values from various campaigns
    (Abdo+ 2011, Baloković+ 2016, MAGIC Collaboration+ 2021).
    You should replace these with actual published data for real science.
    
    Returns
    -------
    data_points : list of dicts
    """
    data_points = [
        # Radio (VLA/VLBA)
        {"log_nu": 9.16,  "log_nuFnu": -13.0, "log_nuFnu_err": 0.1},   # 1.4 GHz
        {"log_nu": 9.69,  "log_nuFnu": -12.7, "log_nuFnu_err": 0.1},   # 4.9 GHz
        {"log_nu": 10.15, "log_nuFnu": -12.4, "log_nuFnu_err": 0.1},   # 14 GHz
        {"log_nu": 10.56, "log_nuFnu": -12.1, "log_nuFnu_err": 0.1},   # 37 GHz
        
        # Optical (R-band)
        {"log_nu": 14.67, "log_nuFnu": -10.5, "log_nuFnu_err": 0.05},
        
        # UV (Swift UVOT)
        {"log_nu": 15.08, "log_nuFnu": -10.3, "log_nuFnu_err": 0.1},
        
        # X-ray (Swift XRT / Chandra)
        {"log_nu": 17.38, "log_nuFnu": -10.0, "log_nuFnu_err": 0.05},  # 1 keV
        {"log_nu": 18.08, "log_nuFnu": -10.2, "log_nuFnu_err": 0.05},  # 5 keV
        {"log_nu": 18.38, "log_nuFnu": -10.5, "log_nuFnu_err": 0.1},   # 10 keV
        
        # Fermi-LAT (HE gamma-rays)
        {"log_nu": 22.38, "log_nuFnu": -10.8, "log_nuFnu_err": 0.15},  # 1 GeV
        {"log_nu": 23.38, "log_nuFnu": -10.5, "log_nuFnu_err": 0.2},   # 10 GeV
        {"log_nu": 24.08, "log_nuFnu": -10.3, "log_nuFnu_err": 0.3},   # 50 GeV
        
        # MAGIC/VERITAS (VHE gamma-rays)
        {"log_nu": 25.08, "log_nuFnu": -10.5, "log_nuFnu_err": 0.2},   # 500 GeV
        {"log_nu": 25.58, "log_nuFnu": -10.8, "log_nuFnu_err": 0.3},   # 1.5 TeV
        {"log_nu": 26.08, "log_nuFnu": -11.3, "log_nuFnu_err": 0.4},   # 5 TeV
    ]
    
    return data_points


# ============================================================================
# Plotting utilities
# ============================================================================
def plot_posterior_corner(samples, param_names, true_values=None, save_path=None):
    """Plot corner plot of posterior samples."""
    try:
        import corner
    except ImportError:
        print("Install corner: pip install corner")
        return
    
    import matplotlib.pyplot as plt
    
    fig = corner.corner(
        samples,
        labels=param_names,
        truths=true_values,
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True,
        title_kwargs={"fontsize": 10},
    )
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Corner plot saved to {save_path}")
    
    plt.show()


def plot_sed_posterior_predictions(
    samples, nu_grid, z, d_L, 
    data_points=None, n_draws=100,
    save_path=None
):
    """
    Plot posterior predictive SEDs by drawing parameter samples
    and computing the model SED for each.
    """
    import matplotlib.pyplot as plt
    
    log_nu_grid = np.log10(nu_grid)
    nu_grid_jax = jnp.array(nu_grid)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Draw random posterior samples and compute SEDs
    idx = np.random.choice(len(samples), size=n_draws, replace=False)
    seds = []
    
    for i in idx:
        theta = jnp.array(samples[i])
        log_nuFnu = compute_sed(theta, nu_grid_jax, z, d_L)
        seds.append(np.array(log_nuFnu))
    
    seds = np.array(seds)
    
    # Plot individual draws (faint)
    for sed in seds:
        ax.plot(log_nu_grid, sed, color="steelblue", alpha=0.03, lw=0.5)
    
    # Plot median and 68% band
    median = np.median(seds, axis=0)
    lo = np.percentile(seds, 16, axis=0)
    hi = np.percentile(seds, 84, axis=0)
    
    ax.plot(log_nu_grid, median, color="navy", lw=2, label="Median")
    ax.fill_between(log_nu_grid, lo, hi, color="steelblue", alpha=0.3, label="68% CI")
    
    # Plot observational data
    if data_points:
        obs_nu = [dp["log_nu"] for dp in data_points]
        obs_flux = [dp["log_nuFnu"] for dp in data_points]
        obs_err = [dp.get("log_nuFnu_err", 0.1) for dp in data_points]
        
        ax.errorbar(obs_nu, obs_flux, yerr=obs_err, 
                     fmt="o", color="red", ms=5, capsize=3, 
                     label="Observations", zorder=10)
    
    ax.set_xlabel(r"$\log_{10}(\nu / \mathrm{Hz})$", fontsize=13)
    ax.set_ylabel(r"$\log_{10}(\nu F_\nu / \mathrm{erg\,s^{-1}\,cm^{-2}})$", fontsize=13)
    ax.set_xlim(8.5, 28)
    ax.set_ylim(-16, -8)
    ax.legend(fontsize=11)
    ax.set_title("Posterior Predictive SED", fontsize=14)
    ax.grid(True, alpha=0.3)
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"SED plot saved to {save_path}")
    
    plt.show()


# ============================================================================
# Main CLI
# ============================================================================
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="SBI Pipeline for Blazar SSC Model")
    subparsers = parser.add_subparsers(dest="command")
    
    # Generate command
    gen_parser = subparsers.add_parser("generate", help="Generate simulation bank")
    gen_parser.add_argument("--n_sims", type=int, default=50000)
    gen_parser.add_argument("--source", type=str, default="mrk421")
    gen_parser.add_argument("--output", type=str, default="sims.h5")
    gen_parser.add_argument("--seed", type=int, default=42)
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train NPE")
    train_parser.add_argument("--bank", type=str, default="sims.h5")
    train_parser.add_argument("--model", type=str, default="npe_model.pt")
    train_parser.add_argument("--epochs", type=int, default=200)
    
    # Infer command
    infer_parser = subparsers.add_parser("infer", help="Run inference")
    infer_parser.add_argument("--model", type=str, default="npe_model.pt")
    infer_parser.add_argument("--source", type=str, default="mrk421")
    infer_parser.add_argument("--n_samples", type=int, default=10000)
    
    args = parser.parse_args()
    
    if args.command == "generate":
        generate_simulation_bank(
            n_sims=args.n_sims,
            source_name=args.source,
            output_path=args.output,
            seed=args.seed,
        )
    
    elif args.command == "train":
        posterior, param_names = train_npe(
            bank_path=args.bank,
            model_path=args.model,
            max_epochs=args.epochs,
        )
    
    elif args.command == "infer":
        # Prepare observation
        data_points = get_mrk421_example_data()
        x_obs = prepare_observation(data_points)
        
        # Infer
        samples, param_names = infer_posterior(
            x_obs, model_path=args.model, n_samples=args.n_samples
        )
        
        # Print summary
        print("\nPosterior summary (median ± 1σ):")
        print("-" * 50)
        for i, name in enumerate(param_names):
            med = np.median(samples[:, i])
            lo = np.percentile(samples[:, i], 16)
            hi = np.percentile(samples[:, i], 84)
            print(f"  {name:30s}: {med:.3f}  (+{hi-med:.3f} / {lo-med:.3f})")
        
        # Plot
        source_info = SOURCES[args.source]
        nu_grid, _, _ = make_frequency_grid()
        
        plot_posterior_corner(samples, param_names, save_path="corner.png")
        plot_sed_posterior_predictions(
            samples, nu_grid, source_info["z"], source_info["d_L_cm"],
            data_points=data_points, save_path="sed_posterior.png"
        )
    
    else:
        parser.print_help()
