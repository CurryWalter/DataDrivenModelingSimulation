import numpy as np

def extract_result(sim, key):
    res = sim.results[key]
    return np.asarray(res.values if hasattr(res, 'values') else res, dtype=float)