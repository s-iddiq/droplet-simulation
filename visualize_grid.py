"""
Visualize 10 droplet simulations in a single 2x5 grid video.

Usage:
    python3 visualize_grid.py

Expects files: droplet_output_0.csv ... droplet_output_9.csv
in the current directory.

Output: droplet_grid_10sims.mp4
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle
from matplotlib.animation import FuncAnimation, FFMpegWriter
import os
import sys


# ─── Configuration ────────────────────────────────────────────────────
N_SIMS = 10
NROWS, NCOLS = 2, 5
FIG_WIDTH, FIG_HEIGHT = 28, 14  # inches (wide 2x5 layout)
DPI = 150
FPS = 20
OUTPUT_FILE = "droplet_grid_10sims.mp4"

# View limits matching the simulation domain
XLIM = (-10, 10)
YLIM = (-16, 16)

# Obstacle diameter (from simulation parameters)
D_OBSTS = 1.0 / 6.0

# Max frames in the video (caps runtime; increase for full sim)
MAX_VIDEO_FRAMES = 600


# ─── Data Loading ─────────────────────────────────────────────────────

def load_data(filename):
    """Load droplet data from C++ output CSV file."""
    obstacles_x = []
    obstacles_y = []
    frames = {}

    with open(filename, 'r') as f:
        section = None
        for line in f:
            line = line.strip()
            if line.startswith('# Obstacles'):
                section = 'obstacles'
                continue
            elif line.startswith('# Droplet Trajectories'):
                section = 'trajectories'
                continue
            elif line.startswith('#') or not line:
                continue

            if section == 'obstacles':
                parts = line.split(',')
                obstacles_x.append(float(parts[0]))
                obstacles_y.append(float(parts[1]))

            elif section == 'trajectories':
                parts = line.split(',')
                frame = int(parts[0])
                droplet_id = int(parts[1])
                num_verts = int(parts[2])
                L0 = float(parts[3])
                coords = [float(p) for p in parts[4:]]
                x = coords[0::2]
                y = coords[1::2]
                if frame not in frames:
                    frames[frame] = []
                frames[frame].append((droplet_id, L0, np.array(x), np.array(y)))

    return np.array(obstacles_x), np.array(obstacles_y), frames


# ─── Main ─────────────────────────────────────────────────────────────

def main():
    # Load all simulations
    sims = []
    for i in range(N_SIMS):
        fname = f"droplet_output_{i}.csv"
        if not os.path.exists(fname):
            print(f"ERROR: {fname} not found. Run the simulations first.")
            sys.exit(1)
        print(f"Loading {fname}...")
        obs_x, obs_y, frames = load_data(fname)
        frame_nums = sorted(frames.keys())
        sims.append({
            'obs_x': obs_x,
            'obs_y': obs_y,
            'frames': frames,
            'frame_nums': frame_nums,
        })
    print(f"All {N_SIMS} simulations loaded.\n")

    # Determine unified frame count: use the shortest simulation's length,
    # subsampled to at most MAX_VIDEO_FRAMES
    min_n_frames = min(len(s['frame_nums']) for s in sims)
    step = max(1, min_n_frames // MAX_VIDEO_FRAMES)
    # Build the index list each subplot will use (into its own frame_nums)
    n_video_frames = len(range(0, min_n_frames, step))
    print(f"Frames per sim: {min_n_frames}, step={step}, video frames={n_video_frames}")

    # ── Set up figure ──────────────────────────────────────────────────
    fig, axes = plt.subplots(NROWS, NCOLS, figsize=(FIG_WIDTH, FIG_HEIGHT))
    fig.patch.set_facecolor('#0a0a0a')
    fig.subplots_adjust(left=0.02, right=0.98, top=0.94, bottom=0.02,
                        hspace=0.08, wspace=0.04)
    fig.suptitle("Droplet Breakup Simulations  (10 independent runs)",
                 fontsize=18, color='white', fontweight='bold')

    # Color palette for droplets
    drop_cmap = plt.cm.Set1
    drop_colors = [drop_cmap(i / 10) for i in range(10)]

    # Draw static obstacles once and store axis references
    ax_list = axes.flatten()
    for idx, ax in enumerate(ax_list):
        ax.set_facecolor('#111111')
        ax.set_xlim(XLIM)
        ax.set_ylim(YLIM)
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"Sim {idx}", fontsize=11, color='white', pad=4)

        # Obstacles
        s = sims[idx]
        for ox, oy in zip(s['obs_x'], s['obs_y']):
            c = Circle((ox, oy), D_OBSTS / 2, color='#555555', linewidth=0)
            ax.add_patch(c)

    # Pre-create lists to hold mutable droplet patches per axis
    droplet_patches = [[] for _ in range(N_SIMS)]
    frame_texts = []
    for idx, ax in enumerate(ax_list):
        txt = ax.text(0.02, 0.97, '', transform=ax.transAxes,
                      fontsize=8, color='#aaaaaa', verticalalignment='top',
                      fontfamily='monospace')
        frame_texts.append(txt)

    # ── Animation update ───────────────────────────────────────────────
    def update(vidx):
        artists = []
        for idx in range(N_SIMS):
            ax = ax_list[idx]
            s = sims[idx]

            # Remove old patches
            for p in droplet_patches[idx]:
                p.remove()
            droplet_patches[idx].clear()

            # Get frame data
            fi = min(vidx * step, len(s['frame_nums']) - 1)
            fnum = s['frame_nums'][fi]
            fdata = s['frames'][fnum]

            for droplet_id, L0, x, y in fdata:
                verts = list(zip(x, y))
                color = drop_colors[droplet_id % len(drop_colors)]
                poly = Polygon(verts, closed=True,
                               facecolor=(*color[:3], 0.8),
                               edgecolor='white', linewidth=0.3)
                ax.add_patch(poly)
                droplet_patches[idx].append(poly)
                artists.append(poly)

            frame_texts[idx].set_text(f"f={fnum}  n={len(fdata)}")
            artists.append(frame_texts[idx])

        return artists

    print(f"\nRendering {n_video_frames} frames to {OUTPUT_FILE} @ {FPS} fps ...")
    anim = FuncAnimation(fig, update, frames=n_video_frames, blit=False)

    writer = FFMpegWriter(fps=FPS, codec='libx264',
                          extra_args=['-pix_fmt', 'yuv420p',
                                      '-crf', '20',
                                      '-preset', 'medium'])
    anim.save(OUTPUT_FILE, writer=writer, dpi=DPI)
    plt.close(fig)

    size_mb = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
    print(f"\nDone! Saved {OUTPUT_FILE} ({size_mb:.1f} MB)")
    print(f"Resolution: {int(FIG_WIDTH*DPI)} x {int(FIG_HEIGHT*DPI)}")


if __name__ == "__main__":
    main()
