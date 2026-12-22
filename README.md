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
- `02_traffic_2d.ipynb` — two-cell traffic control, the boundary-input regression, the zero sublevel plot, added squares, the one-step comparison and the simulator benchmark.
- `03_traffic_10d.ipynb` — supplementary ten-cell traffic control example.
- `barrier_methods.py` — shared model, trajectory, optimization, comparison and plotting functions.
- `measurements.csv` — the ten measured trials per group for Tables I and II and the four time maps in R5:6. Blank fields are inapplicable.

## How to use

Keep the files in one folder. Open any notebook in Jupyter, select a Python kernel with the listed packages and choose **Run All**. Each notebook generates its own trajectories and displays results inline. The notebooks can run in any order.

The final cell in each of the first two notebooks times the original task and the four time maps. The upper-limit comparison cell times Table II. Each measurement uses one warm-up and ten trials. Local runtimes will vary.

To recover the reported statistics, group the CSV by study, example, method, time map and query cap, retaining blank keys. Take the median of each millisecond column separately. For Table II, also take the minimum and maximum total time and divide the maximum `peak_rss_kib` by 1024 for MiB. Peak memory comes from a separate Linux process per method and cap, including imports and warm-up. It is recorded only in the CSV.
