import numpy as np

class MorrisSampler:

    def __init__(self, problem:dict):
        """
        Initialize the MorrisSampler with the given problem definition.
        
        Parameters:
        - problem: A dictionary containing parameter names and their bounds.
        
        Example:
        problem = {
            'beta': [0.01, 0.5],
            'asymp_factor': [0.1, 1.0],
            'rel_symp_prob': [0.1, 1.0],
            'rel_death_prob': [0.1, 1.0],
        }
        """
        self.problem = problem
        self.params = list(problem.keys())
        self.bounds = list(problem.values())

    def _scale(self, trajectories:list):
        """
        Scale every trajectory point from the normalized range [0, 1] back to the original bounds.

        Parameters:
        - trajectories: List of normalized trajectories to be scaled.

        Returns:
        - List of scaled trajectories in the original parameter bounds.
        """
        trajectories = np.asanyarray(trajectories)
        scaled = np.zeros_like(trajectories, dtype=float)
    
        for j, (min_val, max_val) in enumerate(self.bounds):
            scaled[:, :, j] = trajectories[:, :, j] * (max_val - min_val) + min_val
            
        return scaled

    def _generate_trajectory(self, num_levels:int, rng:np.random.Generator=None):
        """
        Generate a single Morris trajectory.

        Parameters:
        - num_levels: Number of levels for each parameter.
        - rng: Random number generator for reproducibility.

        Returns:
        - A list representing a single trajectory.
        """

        step_size = num_levels / (2 * (num_levels - 1))  # from original paper
        grid_step = 1.0 / (num_levels - 1)

        possible_starting_values = np.arange(0, 1.0 - step_size + 1e-9, grid_step)

        # Generate a random starting point in the normalized space
        start_point = rng.choice(possible_starting_values, size=len(self.params), replace=True)

        # Randomly permute the order of parameters to perturb
        rand_order = rng.permutation(len(self.params))

        directions = rng.choice([-1, 1], size=len(self.params))  # Randomly choose to increase or decrease
        for i, direction in enumerate(directions):
            if direction == -1:
                start_point[i] = start_point[i] + step_size # Ensure we stay within bounds

        trajectory = [start_point]
        
        for i in rand_order:
            new_point = start_point.copy()
            new_point[i] = new_point[i] + directions[i] * step_size
            trajectory.append(new_point)
            start_point = new_point  # Update start point for next perturbation

        return np.array(trajectory)

    def _calculate_distance(self, traj1 :np.ndarray, traj2:np.ndarray):
        """
        Calculate the Euclidean distance between two trajectories.

        Parameters:
        - traj1: First trajectory.
        - traj2: Second trajectory.

        Returns:
        - Euclidean distance between the two trajectories.
        """
        diff = traj1[:, np.newaxis, :] - traj2[np.newaxis, :, :] # (k+1, k+1, k)
        distance = np.sum(np.sqrt(np.sum(diff**2, axis=-1)))
        return distance

    def _select_optimal_trajectories(self, trajectories:list, optimal_count:int):
        """
        Select a subset of optimal trajectories based on Pairwise Distances.

        Parameters:
        - trajectories: List of all generated trajectories.
        - optimal_count: Number of optimal trajectories to select.

        Returns:
        - A list of selected optimal trajectories.
        """

        selected_trajectories = []

        # Calculate pairwise distances between trajectories
        dist_matrix = np.zeros((len(trajectories), len(trajectories)))

        for i, traj in enumerate(trajectories):
            for j, other_traj in enumerate(trajectories[i+1:]):
                distance = self._calculate_distance(traj, other_traj)
                dist_matrix[i, j + i + 1] = distance
                dist_matrix[j + i + 1, i] = distance

        # pick the best pair of trajectories with the maximum distance
        selected_indices = []
        best_pair = np.unravel_index(np.argmax(dist_matrix), dist_matrix.shape)
        selected_indices.append(best_pair[0])
        selected_indices.append(best_pair[1])

        while len(selected_indices) < optimal_count:
            best_candidate = -1
            max_min_dist = -1.0
        
            for idx in range(len(trajectories)):
                if idx in selected_indices:
                    continue
                
                # Distance from this candidate to all currently selected trajectories
                dist_to_selected = [dist_matrix[idx, s] for s in selected_indices]
                min_dist = min(dist_to_selected)  # Max-Min distance criterion
                
                if min_dist > max_min_dist:
                    max_min_dist = min_dist
                    best_candidate = idx
                
            selected_indices.append(best_candidate)

        return [trajectories[i] for i in selected_indices]


    def sample(self, N:int = 100, num_levels:int = 4, optimal_trajectories:int = 10, seed:int = 42):
        """
        Generate Morris sampling trajectories. Advanced sampling followed by Campologno et al. 2007. See https://www.asc.ohio-state.edu/statistics/comp_exp/jour.club/CamCarSal_EngModellingSoftware-2007.pdf for more details.

        Parameters:
        - N: Number of trajectories to generate.
        - num_levels: Number of levels for each parameter.
        Determines the step size for each change of parameter. Eq: num_levels / 2 * (num_levels - 1). See Morris 1991 paper for more details.
        - optimal_trajectories: Number of optimal trajectories to generate.
        - seed: Random seed for reproducibility.
        """
        if seed is not None:
            rng = np.random.default_rng(seed)
        else:
            rng = np.random.default_rng()

        all_trajectories = []
        for _ in range(N):
            trajectory = self._generate_trajectory(num_levels, rng)
            all_trajectories.append(trajectory)

        if optimal_trajectories is not None and optimal_trajectories < N and optimal_trajectories > 0:
            trajectories = self._select_optimal_trajectories(all_trajectories, optimal_trajectories)
        else:
            trajectories = all_trajectories

        return np.array(self._scale(trajectories))
class MorrisAnalyzer:
    
    def __init__(self, trajectories:np.ndarray, results:np.ndarray):
        """
        Initialize the MorrisAnalyzer with the given trajectories and results.

        Parameters:
        - trajectories: A 3D numpy array of shape (num_trajectories, num_levels+1, num_params).
        - results: A 2D numpy array of shape (num_trajectories, num_levels+1) containing the simulation results.
        """
        self.trajectories = trajectories
        self.results = results


    def analyze(self):
        """
        Analyze the Morris sampling results to compute sensitivity indices.

        Returns:
        - A dictionary containing the mean and standard deviation of the elementary effects for each parameter.
        """
        num_trajectories, num_levels_plus_one, num_params = self.trajectories.shape
        elementary_effects = np.zeros((num_trajectories, num_params))

        for i in range(num_trajectories):
            for j in range(num_levels_plus_one - 1):  # num_levels_plus_one is k+1
                for k in range(num_params):
                    # Calculate the elementary effect for parameter j in trajectory i
                    delta_y = self.results[i, j+1] - self.results[i, j]
                    delta_x = self.trajectories[i, j+1, k] - self.trajectories[i, j, k]
                    if delta_x != 0:
                        elementary_effects[i, k] = delta_y / delta_x
                        print(f"Trajectory {i}, Level {j}, Parameter {k}: delta_y = {delta_y}, delta_x = {delta_x}")
                    else:
                        elementary_effects[i, k] = 0.0  # Avoid division by zero
        mean_effects = np.mean(np.abs(elementary_effects), axis=0)
        std_effects = np.std(elementary_effects, axis=0)

        return {
            'mean': mean_effects,
            'std': std_effects
        }
