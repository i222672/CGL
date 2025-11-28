"""
Conway's Game of Life — Interactive Python Simulation

Usage:
    python game_of_life_simulation.py --size 200 --density 0.25 --boundary periodic --steps 1000 --interval 50 --seed 123

Features:
- Implements Conway's Game of Life (B3/S23).
- Two boundary modes: 'periodic' (wrap-around) and 'finite' (no wrap — edges are treated as having fewer neighbors).
- Graphical display using matplotlib's imshow with live animation (FuncAnimation).
- Records alive-fraction over time and saves it to a CSV file if requested.
- Optional: save an animation as MP4 (requires ffmpeg) or GIF.

Dependencies:
- numpy
- matplotlib
- pandas (optional, for saving CSV)

This file is self-contained and intended to be run as a script.

"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
import time
import os

try:
    import pandas as pd
    _HAS_PANDAS = True
except Exception:
    _HAS_PANDAS = False


def count_neighbors(grid, periodic=True):
    """Count neighbors for every cell.

    Parameters
    ----------
    grid : 2D ndarray of {0,1}
    periodic : bool
        If True, use wrap-around (toroidal). If False, finite boundaries.

    Returns
    -------
    n : 2D ndarray (same shape) with neighbor counts (0..8)
    """
    if periodic:
        # Use numpy.roll for fast neighbor sums
        n = np.roll(grid, 1, axis=0) + np.roll(grid, -1, axis=0) + \
            np.roll(grid, 1, axis=1) + np.roll(grid, -1, axis=1) + \
            np.roll(np.roll(grid, 1, axis=0), 1, axis=1) + \
            np.roll(np.roll(grid, 1, axis=0), -1, axis=1) + \
            np.roll(np.roll(grid, -1, axis=0), 1, axis=1) + \
            np.roll(np.roll(grid, -1, axis=0), -1, axis=1)
        return n
    else:
        # Finite boundary: pad with zeros and sum shifted windows
        padded = np.pad(grid, pad_width=1, mode='constant', constant_values=0)
        out = np.zeros_like(grid, dtype=int)
        # sum the 8 neighbors manually via slicing
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                out += padded[1 + dx: 1 + dx + grid.shape[0], 1 + dy: 1 + dy + grid.shape[1]]
        return out


def step(grid, periodic=True):
    """Compute one Game of Life step (B3/S23)."""
    n = count_neighbors(grid, periodic=periodic)
    birth = (grid == 0) & (n == 3)
    survive = (grid == 1) & ((n == 2) | (n == 3))
    return (birth | survive).astype(np.uint8)


def random_grid(size, density=0.3, seed=None):
    rng = np.random.default_rng(seed)
    return (rng.random((size, size)) < density).astype(np.uint8)


def run_simulation(size=100, density=0.25, steps=500, boundary='periodic', seed=None,
                   interval=100, save_csv=None, save_anim=None, show=True, cmap='viridis'):
    """Run interactive simulation with matplotlib animation.

    Parameters
    ----------
    size : int
        Grid is size x size.
    density : float
        Initial alive probability.
    steps : int
        Number of steps to run in total (animation frames will stop earlier if requested).
    boundary : {'periodic','finite'}
    seed : int or None
    interval : int
        Interval between frames in milliseconds (passed to FuncAnimation).
    save_csv : str or None
        Path to save alive-fraction time series as CSV.
    save_anim : str or None
        Path to save animation (mp4/gif). Requires ffmpeg or imagemagick installed.
    show : bool
        If True, call plt.show() to display the animation.
    cmap : str
        Matplotlib colormap for display (binary-like display recommended, e.g. 'gray' or 'viridis').
    """
    periodic = (boundary == 'periodic')
    grid = random_grid(size, density, seed)

    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(grid, interpolation='nearest', cmap=cmap, vmin=0, vmax=1)
    ax.set_title(f"Conway's Game of Life — {size}x{size} | boundary={boundary} | density={density}")
    ax.axis('off')

    alive_frac = []
    frames_done = {'count': 0}

    # for steady detection, keep last few grids (optional)
    last_grids = []
    steady_detect_window = 20

    def init():
        im.set_data(grid)
        return (im,)

    def update(frame):
        nonlocal grid
        # compute next
        new_grid = step(grid, periodic=periodic)
        frames_done['count'] += 1
        grid = new_grid
        im.set_data(grid)
        af = float(grid.mean())
        alive_frac.append(af)

        # update title with stats
        ax.set_title(f"Conway's GoL — step {frames_done['count']} | alive={af:.4f}")

        # steady / extinction checks (not stopping animation, just printing)
        last_grids.append(grid.copy())
        if len(last_grids) > steady_detect_window:
            last_grids.pop(0)
            # check if looped back to earlier state
            for prev in last_grids[:-1]:
                if np.array_equal(prev, grid):
                    print(f"Detected short-period oscillation at step {frames_done['count']}")
                    break

        if grid.sum() == 0:
            print(f"All cells extinct at step {frames_done['count']}")

        return (im,)

    anim = animation.FuncAnimation(fig, update, frames=steps, init_func=init,
                                   interval=interval, blit=True)

    # Optionally save CSV
    if save_csv is not None:
        if _HAS_PANDAS:
            df = pd.DataFrame({'step': np.arange(1, len(alive_frac) + 1), 'alive_fraction': alive_frac})
            df.to_csv(save_csv, index=False)
        else:
            # fallback to numpy
            arr = np.column_stack((np.arange(1, len(alive_frac) + 1), np.array(alive_frac)))
            header = 'step,alive_fraction'
            np.savetxt(save_csv, arr, delimiter=',', header=header, comments='')
        print(f"Saved alive-fraction CSV to: {save_csv}")

    # Optionally save animation (blocking call if large)
    if save_anim is not None:
        print(f"Saving animation to {save_anim} (this may take some time)...")
        # matplotlib will guess writer based on extension (ffmpeg for mp4)
        anim.save(save_anim, dpi=150)
        print("Animation saved.")

    if show:
        plt.show()

    # return final grid and alive fraction time series
    return grid, np.array(alive_frac)


def parse_cmdline():
    p = argparse.ArgumentParser(description="Conway's Game of Life — interactive simulator")
    p.add_argument('--size', type=int, default=200, help='Grid size (NxN)')
    p.add_argument('--density', type=float, default=0.25, help='Initial alive density (0..1)')
    p.add_argument('--steps', type=int, default=1000, help='Number of steps/frames to run')
    p.add_argument('--interval', type=int, default=50, help='Frame interval in ms for animation')
    p.add_argument('--boundary', choices=['periodic', 'finite'], default='periodic', help='Boundary mode')
    p.add_argument('--seed', type=int, default=None, help='Random seed')
    p.add_argument('--save-csv', type=str, default=None, help='Save alive fraction time series to CSV')
    p.add_argument('--save-anim', type=str, default=None, help='Save animation (mp4/gif) to this path')
    p.add_argument('--no-show', action='store_true', help='Do not call plt.show() (useful when saving only)')
    p.add_argument('--cmap', type=str, default='viridis', help='Matplotlib colormap for display')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_cmdline()
    out_dir = os.getcwd()
    timestamp = int(time.time())

    # default CSV name if requested
    csv_path = None
    if args.save_csv is None:
        # create default file in current directory with timestamp
        csv_path = None
    else:
        csv_path = args.save_csv

    anim_path = args.save_anim

    grid, alive_ts = run_simulation(size=args.size,
                                   density=args.density,
                                   steps=args.steps,
                                   boundary=args.boundary,
                                   seed=args.seed,
                                   interval=args.interval,
                                   save_csv=csv_path,
                                   save_anim=anim_path,
                                   show=not args.no_show,
                                   cmap=args.cmap)

    # If the user didn't specify a CSV but wants results saved automatically, offer default
    if args.save_csv is None:
        default_csv = os.path.join(out_dir, f"gol_alive_fraction_{args.size}x{args.size}_{args.boundary}_{timestamp}.csv")
        try:
            if _HAS_PANDAS:
                pd.DataFrame({'step': np.arange(1, len(alive_ts) + 1), 'alive_fraction': alive_ts}).to_csv(default_csv, index=False)
            else:
                arr = np.column_stack((np.arange(1, len(alive_ts) + 1), alive_ts))
                np.savetxt(default_csv, arr, delimiter=',', header='step,alive_fraction', comments='')
            print(f"Saved default CSV to {default_csv}")
        except Exception as e:
            print(f"Could not save default CSV: {e}")

    print("Simulation finished.")
