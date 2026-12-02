import sys
import os
import numpy as np
import covasim as cv

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from SALib.sample.morris import sample
from SALib.analyze.morris import analyze
from src import base_pars, N_RUNS

RANDOM_SEED = 42

if __name__ == "__main__":

    # Define model parameters and their bounds to sample 
    params = {
        'beta': [0.01, 0.5],
        'asymp_factor': [0.1, 1.0],
        'rel_symp_prob': [0.1, 1.0],
        'rel_death_prob': [0.1, 1.0],
    }

    # defining problem for SALib
    problem = {
        'num_vars': len(params),
        'names': list(params.keys()),
        'bounds': list(params.values())
    }

    # Generate trajectories using Morris method
    trajectories = sample(problem, N=100, num_levels=4, optimal_trajectories=10, seed=RANDOM_SEED)
    print(trajectories.shape)

    total_runs = trajectories.shape[0] * N_RUNS

    # generate a distinct, fresh random seed for every run on each execution
    seeds = np.random.SeedSequence().generate_state(total_runs)

    cum_deaths_per_trajectory = []

    # run simulation for each trajectory number of N_RUNS times for statistical significance
    for i, trajectory in enumerate(trajectories):
        print(f"Running trajectory {i+1}/{trajectories.shape[0]} with parameters: {dict(zip(problem['names'], trajectory))}")

        cum_deaths_per_run = []

        for j in range(N_RUNS):
            seed = int(seeds[i * N_RUNS + j])
            sim = cv.Sim(pars={**base_pars, **dict(zip(problem['names'], trajectory))}, rand_seed=seed)
            sim.run()

            cum_deaths = sim.results['cum_deaths'].values[-1]
            cum_deaths_per_run.append(cum_deaths)

        cum_deaths_per_trajectory.append(cum_deaths_per_run)

    mean_cum_deaths_per_trajectory = np.mean(cum_deaths_per_trajectory, axis=1) 

    # morris analysis   
    analysis_results = analyze(problem, trajectories, mean_cum_deaths_per_trajectory, seed=RANDOM_SEED, conf_level=0.95, print_to_console=True, num_levels=4)