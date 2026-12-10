import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

sns.set_theme(style="whitegrid")

# plots for the covasim simulations are provided in analysis.py, as the plots are created with the inbuilt covasim plotting function
class PlotTrajectories:
    def __init__(self, param_names, trajectories):
        """
        Parameters:
        - param_names: list of parameter names (same order as the last axis of trajectories).
        - trajectories: array of shape (n_trajectories, k+1, k) as returned by MorrisSampler.sample().
        """
        self.param_names = list(param_names)
        self.trajectories = np.asarray(trajectories)

    def plot(self, cmap="viridis", dodge=0.25, save_path=None):
        """
        Categorical plot per trajectory: parameters on the x-axis, parameter values on the y-axis.
        Every point (level) of a trajectory is drawn as one line across all parameters,
        colored by its position in the trajectory (level 0 = start point, level k = last point).

        Parameters:
        - cmap: name of the colormap used to color the levels.
        - dodge: horizontal spread of the levels around each category, so overlapping lines stay visible.
        - save_path: if given, the figure is saved to this path.
        """
        n_traj, n_levels, k = self.trajectories.shape
        x = np.arange(k)
        colors = sns.color_palette(cmap, n_levels)
        offsets = np.linspace(-dodge / 2, dodge / 2, n_levels) if n_levels > 1 else [0.0]

        n_cols = min(n_traj, 3)
        n_rows = int(np.ceil(n_traj / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows),
                                 sharey=True, squeeze=False)

        for t, trajectory in enumerate(self.trajectories):
            ax = axes.flat[t]
            for level, point in enumerate(trajectory):
                ax.plot(x + offsets[level], point, marker="o", color=colors[level],
                        label=f"Level {level}")
            ax.set_xticks(x)
            ax.set_xticklabels(self.param_names, rotation=30, ha="right")
            ax.set_title(f"Trajectory {t + 1}")
            ax.set_ylabel("Parameter value")

        # hide unused subplots
        for ax in axes.flat[n_traj:]:
            ax.set_visible(False)

        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, title="Level", loc="center right")
        fig.tight_layout(rect=(0, 0, 0.9, 1))

        if save_path is not None:
            fig.savefig(save_path, dpi=150)
        plt.show()
        return fig

class PlotMorrisResults:
    def __init__(self, param_names, mu_star, sigma):
        """
        Parameters:
        - param_names: list of parameter names (same order as mu_star and sigma).
        - mu_star: array of shape (k,) containing the mean absolute elementary effects.
        - sigma: array of shape (k,) containing the standard deviation of the elementary effects.
        """
        self.param_names = list(param_names)
        self.mu_star = np.asarray(mu_star)
        self.sigma = np.asarray(sigma)

    def plot(self, save_path=None):
        """
        Scatter plot of Morris results: mu* on the x-axis, sigma on the y-axis.
        Each point represents a parameter, labeled accordingly.

        Parameters:
        - save_path: if given, the figure is saved to this path.
        """
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.bar(self.param_names, self.mu_star, capsize=5, color='skyblue', alpha=0.7) #yerr = self.sigma
        ax.set_xticks(range(len(self.param_names)))
        ax.set_xticklabels(self.param_names, ha="right")
        ax.set_ylabel("Mean Absolute Elementary Effect (mu*)")
        ax.set_xlabel("Parameter")
        ax.set_title("Morris Sensitivity Analysis Results")
        ax.grid(False, axis='x')

        if save_path is not None:
            fig.savefig(save_path, dpi=150)
        plt.show()
        return fig
