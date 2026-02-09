import marimo

__generated_with = "0.19.9"
app = marimo.App(width="medium")


@app.cell
def _():
    import numpy as np

    _ = np.random.seed(0)

    def lotka_volterra(y, alpha, beta, delta, gamma):
        prey, predator = y
        dprey_dt = alpha * prey - beta * prey * predator
        dpredator_dt = delta * prey * predator - gamma * predator
        return np.asarray([dprey_dt, dpredator_dt])

    def simulate(parameters):
        alpha = parameters[0]
        beta = parameters[1]
        delta = parameters[2]
        gamma = parameters[3]

        y0 = np.asarray([70.0, 2.0])  # Initial populations
        t_span = 200  # Total simulation time
        dt = 0.1  # Time step

        timesteps = int(t_span / dt)
        y = np.zeros((timesteps, 2))
        y[0] = y0

        for i in range(1, timesteps):
            y[i] = y[i-1] + lotka_volterra(y[i-1], alpha, beta, delta, gamma) * dt

        return y

    return np, simulate


@app.cell
def _(np, simulate):
    import matplotlib.pyplot as plt

    time_vec = np.arange(0, 200, 0.1)
    observation = simulate(np.asarray([0.1, 0.02, 0.01, 0.1]))
    fig, ax = plt.subplots(1, 1, figsize=(6, 3))
    _ = ax.plot(time_vec, observation)
    _ = ax.legend(["Prey", "Predator"])
    _ = ax.set_xlabel("Time")
    _ = ax.set_ylabel("Population")
    fig
    return observation, plt, time_vec


@app.cell
def _(np):
    def summarize_simulation(simulation_result):
        observation_noise = np.reshape(
            np.random.randn(2000 * 2),
            (2000, 2)
        )
        noisy_sim = simulation_result + observation_noise

        prey_population = noisy_sim[:, 0]
        predator_population = noisy_sim[:, 1]
        summary = [
            np.max(prey_population).item(),
            np.max(predator_population).item(),
            np.mean(prey_population).item(),
            np.mean(predator_population).item()
        ]
        return np.asarray(summary)

    return (summarize_simulation,)


@app.cell
def _():
    import torch

    _ = torch.manual_seed(42)
    from sbi.utils import BoxUniform

    lower_bound = torch.as_tensor([0.05, 0.01, 0.005, 0.005])
    upper_bound = torch.as_tensor([0.15, 0.03, 0.03, 0.15])
    prior = BoxUniform(low=lower_bound, high=upper_bound)
    return prior, torch


@app.cell
def _(prior):
    theta = prior.sample((10_000,))
    return (theta,)


@app.cell
def _(np, simulate):
    from joblib import Parallel, delayed


    def parallel_simulate(theta):
        # Our simulator uses numpy, but prior samples are in PyTorch.
        theta_np = theta.numpy()

        num_workers = 8
        simulation_outputs = Parallel(n_jobs=num_workers)(
            delayed(simulate)(batch)
            for batch in theta_np
        )
        return np.asarray(simulation_outputs)

    return (parallel_simulate,)


@app.cell
def _(np, parallel_simulate, summarize_simulation, theta, torch):
    # This takes a few seconds.
    simulation_outputs = parallel_simulate(theta)
    x = torch.as_tensor(np.asarray([summarize_simulation(sim) for sim in simulation_outputs]), dtype=torch.float32)

    print("theta.shape", theta.shape)
    print("x.shape", x.shape)

    return simulation_outputs, x


@app.cell
def _(observation, summarize_simulation):
    x_obs = summarize_simulation(observation)
    print(x_obs.shape)
    return (x_obs,)


@app.cell
def _(x, x_obs):
    from sbi.analysis import pairplot

    plot = pairplot(
        samples=x,
        points=x_obs[None, :],  # `points` needs a batch dimension.
        limits=[[40, 70], [0, 200], [0, 20], [0, 50]],
        figsize=(4, 4),
    )
    plot 
    return (pairplot,)


@app.cell
def _():
    from sbi.inference import NPE

    inference = NPE(density_estimator="nsf")
    return (inference,)


@app.cell
def _(inference, theta, x):
    posterior_net = inference.append_simulations(theta, x).train()
    return


@app.cell
def _(inference):
    from sbi.analysis import plot_summary

    summ = plot_summary(
        inference,
        tags=["training_loss", "validation_loss"],
        figsize=(10, 2),
    )
    summ
    # All training logs are available in `trainer.summary`.
    return


@app.cell
def _(inference):
    posterior = inference.build_posterior()
    print(posterior)
    return (posterior,)


@app.cell
def _(x_obs):
    print("Observation: ", x_obs)
    return


@app.cell
def _(posterior, x_obs):
    samples = posterior.sample((1_000,), x=x_obs)
    return (samples,)


@app.cell
def _(pairplot, samples):
    # from sbi.analysis import pairplot

    post = pairplot(
        samples,
        limits=[[0.05, 0.2], [0.01, 0.05], [0.005, 0.05], [0.005, 0.2]],
        ticks=[[0.05, 0.2], [0.01, 0.05], [0.005, 0.05], [0.005, 0.2]],
        figsize=(5, 5),
        labels=[r"$\alpha$", r"$\beta$", r"$\delta$", r"$\gamma$"]
    )
    post
    return


@app.cell
def _(
    np,
    parallel_simulate,
    posterior,
    simulation_outputs,
    summarize_simulation,
    torch,
    x_obs,
):
    posterior_samples = posterior.sample((10,), x=x_obs)
    posterior_predictives = parallel_simulate(posterior_samples)

    posterior_predictive_summary_stats = torch.as_tensor(
        np.asarray([summarize_simulation(sim) for sim in simulation_outputs]),
        dtype=torch.float32
    )
    return (posterior_predictives,)


@app.cell
def _(observation, plt, posterior_predictives, time_vec):
    fig1, ax1 = plt.subplots(1, 1, figsize=(6, 3))
    _ = ax1.plot(time_vec, observation[:, 0], c="b")
    _ = ax1.plot(time_vec, observation[:, 1], c="orange")
    for i in range(10):
        _ = ax1.plot(time_vec, posterior_predictives[i, :, 0], c="b", alpha=0.2)
        _ = ax1.plot(time_vec, posterior_predictives[i, :, 1], c="orange", alpha=0.2)
    _ = ax1.legend(["Prey", "Predator"])
    _ = ax1.set_xlabel("Time")
    _ = ax1.set_ylabel("Population")
    ax1
    return


@app.cell
def _(np, parallel_simulate, prior, summarize_simulation, torch):
    num_sbc_samples = 200  # choose a number of sbc runs, should be ~100s

    prior_samples = prior.sample((num_sbc_samples,))

    prior_predictives = parallel_simulate(prior_samples)
    prior_predictive_summary_stats = torch.as_tensor(
        np.asarray([summarize_simulation(sim) for sim in prior_predictives]),
        dtype=torch.float32
    )
    return prior_predictive_summary_stats, prior_samples


@app.cell
def _(posterior, prior_predictive_summary_stats, prior_samples):
    from sbi.diagnostics import run_sbc

    # run SBC: for each inference we draw 1000 posterior samples.
    num_posterior_samples = 1_000
    ranks, dap_samples = run_sbc(
        prior_samples,
        prior_predictive_summary_stats,
        posterior,
        reduce_fns=lambda theta, x: -posterior.log_prob(theta, x),
        num_posterior_samples=num_posterior_samples,
        use_batched_sampling=False,  # `True` can give speed-ups, but can cause memory issues.
    )

    return num_posterior_samples, ranks


@app.cell
def _(num_posterior_samples, ranks):
    from sbi.analysis.plot import sbc_rank_plot

    fig2, ax2 = sbc_rank_plot(
        ranks,
        num_posterior_samples,
        plot_type="cdf",
        num_bins=20,
        figsize=(5, 3),
    )
    ax2
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
