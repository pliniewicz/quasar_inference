import marimo

__generated_with = "0.19.9"
app = marimo.App(width="medium")


@app.cell
def _():
    import torch
    from sbi.utils import BoxUniform
    from sbi.inference import NPE

    return BoxUniform, NPE, torch


@app.cell
def _(torch):
    _ = torch.manual_seed(0)

    num_dim = 3
    def simulator(theta):
        # Linear Gaussian.
        return theta + 1.0 + torch.randn_like(theta) * 0.1

    return num_dim, simulator


@app.cell
def _(BoxUniform, num_dim, torch):
    prior = BoxUniform(low=-2 * torch.ones(num_dim), high=2 * torch.ones(num_dim))
    return (prior,)


@app.cell
def _(prior, simulator):
    num_simulations = 2000
    theta = prior.sample((num_simulations,))
    x = simulator(theta)
    print("theta.shape", theta.shape)
    print("x.shape", x.shape)
    return theta, x


@app.cell
def _(NPE, prior, theta, x):
    inference = NPE(prior=prior)
    inference = inference.append_simulations(theta, x)
    return (inference,)


@app.cell
def _(inference):
    density_estimator = inference.train()
    return


@app.cell
def _(inference):
    posterior = inference.build_posterior()
    print(posterior)
    return (posterior,)


@app.cell
def _(torch):
    x_obs = torch.as_tensor([0.8, 0.6, 0.4])
    return (x_obs,)


@app.cell
def _(posterior, x_obs):
    samples = posterior.sample((10000,), x=x_obs)
    return (samples,)


@app.cell
def _(samples):
    from sbi.analysis import pairplot

    plot = pairplot(
        samples,
        limits=[[-2, 2], [-2, 2], [-2, 2]],
        figsize=(5, 5),
        labels=[r"$\theta_1$", r"$\theta_2$", r"$\theta_3$"]
    )
    plot
    return


@app.cell
def _(posterior, simulator, torch, x_obs):
    theta_posterior = posterior.sample((10000,), x=x_obs)  # Sample from posterior.
    x_predictive = simulator(theta_posterior)  # Simulate data from posterior.
    print("Posterior predictives: ", torch.mean(x_predictive, axis=0))
    print("Observation: ", x_obs)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
