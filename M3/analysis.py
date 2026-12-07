import sys
import os
import numpy as np
import covasim as cv

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from morris import MorrisSampler, MorrisAnalyzer
from plot import PlotTrajectories, PlotMorrisResults
from src import base_pars, N_RUNS

RANDOM_SEED = 42

if __name__ == "__main__":

    # Define model parameters and their bounds to sample 
    params = {
        'rel_beta': [0.1, 2.0],
        'asymp_factor': [0.1, 2.0],
        'rel_severe_prob': [0.1, 2.0],
        'rel_death_prob': [0.1, 2.0],
    }
    param_names = list(params.keys())
    param_len = len(param_names)

    # Generate trajectories using Morris method
    sampler = MorrisSampler(params)
    trajectories = sampler.sample(N=1000, num_levels=4, optimal_trajectories=4)

    X = trajectories.reshape(-1, param_len)  # Reshape to 2D array for analysis
    print("Reshaped trajectories shape:", X.shape)
    print("Generated trajectories shape:", X)
    PlotTrajectories(param_names, trajectories.reshape(-1, param_len+1, param_len)).plot(cmap="viridis", dodge=0.25, save_path="trajectories_plot.png")
    total_runs = X.shape[0] * N_RUNS

    # generate a distinct, fresh random seed for every run on each execution
    seeds = np.random.SeedSequence().generate_state(total_runs)

    cum_deaths_per_trajectory = []

    # run simulation for each trajectory number of N_RUNS times for statistical significance
    for i, row in enumerate(X):

        sim_params = dict(zip(param_names, row))
        print(f"Running params {i+1} of trajectory {int((i)/(param_len+1))+1}/{X.shape[1]} with parameters: {sim_params}")

        cum_deaths_per_run = []

        for j in range(N_RUNS):
            seed = int(seeds[i * N_RUNS + j])
            sim = cv.Sim(pars={**base_pars, **sim_params}, rand_seed=seed)
            sim.run()

            cum_deaths = sim.results['cum_deaths'].values[-1]
            cum_deaths_per_run.append(cum_deaths)

        cum_deaths_per_trajectory.append(cum_deaths_per_run)
        print(f"Completed param {i+1}/{X.shape[0]} with cumulative deaths: {cum_deaths_per_run}")

    mean_cum_deaths_per_run = np.mean(cum_deaths_per_trajectory, axis=1)
    print("mean deaths per run: ", mean_cum_deaths_per_run) 
    mean_cum_deaths_per_trajectory = mean_cum_deaths_per_run.reshape(-1, param_len+1)
    print("Mean cumulative deaths per trajectory:", mean_cum_deaths_per_trajectory)

    # morris analysis   
    analyzer = MorrisAnalyzer(trajectories.reshape(-1,param_len+1, param_len), mean_cum_deaths_per_trajectory)
    analysis_results = analyzer.analyze()
    print(analysis_results)
    PlotMorrisResults(param_names, analysis_results['mean'], analysis_results['std']).plot(save_path="morris_results_plot.png")
