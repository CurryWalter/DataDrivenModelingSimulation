import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

sns.set_theme(style="whitegrid")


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
