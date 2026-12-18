# Trajectory-based safety of monotone systems

## Dependencies

- Python 3.11 with a Jupyter Python kernel (ipykernel)
- JupyterLab or Jupyter Notebook
- NumPy 2.2.3
- SciPy 1.15.2
- CVXPY 1.6.2
- Matplotlib 3.10.1

## Files

- `01_population_10d.ipynb` — robust verification of ten interacting species under bounded disturbances.
- `02_traffic_2d.ipynb` — two-cell traffic control, the zero sublevel plot, the augmented specification and the simulator comparison.
- `03_traffic_10d.ipynb` — supplementary ten-cell traffic control example.
- `barrier_methods.py` — shared model, trajectory, optimization, comparison and plotting functions.

## How to use

Extract all five files into one folder. Open any notebook in Jupyter, select a Python kernel with the listed packages and choose **Run All**. Each notebook generates its own trajectories and displays results inline. The notebooks can run in any order.

The final cell in each of the first two notebooks measures in-memory runtimes. Skip that cell if you only need the numerical results and figures.
