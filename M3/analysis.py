import sys
import os
import numpy as np
import covasim as cv
import seaborn as sns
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

    level_colors = sns.color_palette("viridis", (param_len+1))   # list of RGB tuples, one per level
    # Generate trajectories using Morris method
    sampler = MorrisSampler(params) 
    n_trajectories = 6 # set trajectory amount to 6
    trajectories = sampler.sample(N=1000, num_levels=4, optimal_trajectories=n_trajectories)

    X = trajectories.reshape(-1, param_len)  # Reshape to 2D array for analysis
    print("Reshaped trajectories shape:", X.shape)
    print("Generated trajectories shape:", X)

    # Plot the generated trajectories
    # trajectories are reshaped to (n_trajectories, num_levels+1, param_len) for plotting
    PlotTrajectories(param_names, trajectories.reshape(-1, param_len+1, param_len)).plot(cmap="viridis", dodge=0.25, save_path="trajectories_plot.png")


    total_runs = X.shape[0] * N_RUNS

    # generate a distinct, fresh random seed for every run on each execution
    seeds = np.random.SeedSequence().generate_state(total_runs)

    cum_deaths_per_par = []
    msims_per_par = []

    # run simulation for each trajectory number of N_RUNS times for statistical significance
    for i, row in enumerate(X):

        sim_params = dict(zip(param_names, row))
        print(f"Running params {i+1} of trajectory {int((i)/(param_len+1))+1}/{n_trajectories} with parameters: {sim_params}")

        cum_deaths_per_run = []
        
        sims = []

        # run N_RUNS simulations for each parameter set, as the model is stochastic and we want to capture the variability in outcomes
        # each simulation is appended to the sims list, which is then passed to a MultiSim object for parallel execution
        for j in range(N_RUNS):
            seed = int(seeds[i * N_RUNS + j])
            sims.append(cv.Sim(pars={**base_pars, **sim_params}, rand_seed=seed,
                            label=f"Traj {i // (param_len+1) + 1}, level {i % (param_len+1)}"))

        msim = cv.MultiSim(sims)
        msim.run()                 # also runs the sims in parallel, which saves you a lot of time
        cum_deaths_per_run = [s.results['cum_deaths'].values[-1] for s in msim.sims]
        cum_deaths_per_par.append(cum_deaths_per_run)
        print(f"Completed param {i+1}/{X.shape[0]} with cumulative deaths: {cum_deaths_per_run}")
        msim.mean()  # compute the mean of the MultiSim object, which aggregates the results of the individual simulations
        msims_per_par.append(msim)
        msim.sims = None  # free up memory

    mean_cum_deaths_per_par = np.mean(cum_deaths_per_par, axis=1) #get mean cumulative deaths per parameter set
    mean_cum_deaths_per_trajectory = mean_cum_deaths_per_par.reshape(-1, param_len+1)
    print("Mean cumulative deaths per trajectory:")
    print(mean_cum_deaths_per_trajectory)


    #plot multisims per trajectory, with each level of the trajectory plotted in a different color 

    for t in range(n_trajectories):
        group = msims_per_par[t*(param_len+1):(t+1)*(param_len+1)]
        merged = cv.MultiSim.merge(*group, base=True)   # base=True: keep each mean + its band
        fig = None
        # plot cumulative deaths for each level/parameterconfiguration of the trajectory in a different color
        for level, sim in enumerate(merged.sims):
            fig = sim.plot(fig=fig, to_plot=['cum_deaths'],
                           colors={'cum_deaths': level_colors[level]},
                           labels={'cum_deaths': f"Level {level}"},
                           do_show=False)
        fig.savefig(f"trajectory_{t+1}_cum_deaths_plot.png")
    
    # morris analysis   
    analyzer = MorrisAnalyzer(trajectories.reshape(-1,param_len+1, param_len), mean_cum_deaths_per_trajectory)
    analysis_results = analyzer.analyze()
    print('Analysis results:')
    print(analysis_results)
    #plot morris results
    PlotMorrisResults(param_names, analysis_results['mean'], analysis_results['std']).plot(save_path="morris_results_plot.png")
