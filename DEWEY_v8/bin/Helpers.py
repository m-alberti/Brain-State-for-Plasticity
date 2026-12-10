import os
import math
import numpy as np
import matplotlib.pyplot as plt
from dipy.io.image import load_nifti
from dipy.io.gradients import read_bvals_bvecs
import shutil
import nibabel as nib


def do_HomeMadeSlicesDir(dwi, png_dir, outpng, bval=None, bvec=None):
    """
    Create slice collages (every 2 slices) for each b-shell defined in unique_bvals.
    Groups volumes based on b-value within ±50 tolerance.
    Only saves slices that have >100 non-zero voxels.
    Intensity is scaled based on the lowest and highest value of each volume.

    If bval/bvec are not provided, treats the input as a single 3D volume (or
    processes the first volume of a 4D image without b-shell filtering).
    """
    # --- load data ---
    print(f"Loading: {dwi}")
    data, affine = load_nifti(dwi)
    data = np.nan_to_num(data)
    step = 2

    outpath = os.path.join(png_dir, "HomeMadeSlicesDir")
    os.makedirs(outpath, exist_ok=True)

    # CASE 1 — no bval/bvec: treat as single volume (or 4D without shells)
    if bval is None or bvec is None:
        print("No bval/bvec provided — treating input as a single volume image.")

        if data.ndim == 4:
            print(f"  4D image detected ({data.shape[3]} volumes) — using first volume.")
            vol = data[..., 0]
        else:
            vol = data

        _save_collage(vol, outpath, outpng, label="vol", step=step)

    # CASE 2 — bval/bvec provided: filter by b-shell
    else:
        bvals, bvecs = read_bvals_bvecs(bval, bvec)
        unique_bvals = [0, 500, 1000, 1500, 2000, 2500, 2800, 3000]  # Hard coded

        for val in unique_bvals:
            for dim in range(data.shape[3]):
                if val - 50 < bvals[dim] < val + 50:
                    vol = data[..., dim]
                    _save_collage(vol, outpath, outpng, label=f"b{int(val)}", step=step)
                    break  # stop after the first matching volume


def _save_collage(vol, outpath, outpng, label, step=2):
    """Build and save a slice collage for a single 3D volume."""

    # select slices with enough signal
    slice_idx = [
        i for i in range(0, vol.shape[2], step)
        if np.count_nonzero(vol[:, :, i]) > 100
    ]
    slices = [vol[:, :, i] for i in slice_idx]

    if not slices:
        print(f"  [{label}] No slices with sufficient signal — skipping.")
        return

    # grid layout
    n_slices = len(slices)
    cols = 6
    rows = math.ceil(n_slices / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
    axes = np.atleast_1d(axes).ravel()

    for i in range(rows * cols):
        ax = axes[i]
        if i < n_slices:
            ax.imshow(slices[i].T, cmap="gray", origin="lower")
            ax.set_title(f"z={slice_idx[i]}", fontsize=8)
        ax.axis("off")

    plt.tight_layout(pad=0.5)

    out_file = os.path.join(outpath, f"{outpng}_{label}.png")
    plt.savefig(out_file, bbox_inches="tight", pad_inches=0, dpi=800)
    plt.close()
    print(f"  Saved: {out_file}")


def do_EDDY_RMS(Mrms_file: str, outpath: str, subjid: str = "") -> str:
    """
    Plot movement RMS values from eddy current output.

    Mrms_file : path to .eddy_movement_rms or .eddy_restricted_movement_rms file
    outpath   : output folder where the plot is saved
    subjid    : subject identifier used in the plot title (optional)

    Returns the path of the saved PNG.
    """
    if not os.path.exists(Mrms_file):
        raise FileNotFoundError(f"Input file not found: {Mrms_file}")

    os.makedirs(outpath, exist_ok=True)

    # Output filename mirrors input filename
    base   = os.path.basename(Mrms_file)
    no_ext = os.path.splitext(base)[0]       # strips last extension only
    out    = os.path.join(outpath, f"{no_ext}_RMS.png")

    title_prefix = f"{subjid} — " if subjid else ""

    # Load & plot
    Mrms = np.loadtxt(Mrms_file)
    trend_line = np.poly1d(
        np.polyfit(np.arange(len(Mrms)), Mrms[:, 0], deg=1)
    )(np.arange(len(Mrms)))

    plt.figure(figsize=(25, 5))
    plt.plot(np.arange(len(Mrms)), trend_line, color='black', linestyle='--', linewidth=2, label='Trend (Abs RMS)')
    plt.plot(Mrms[:, 1], marker='o', linestyle='-', color='red',  alpha=0.6, label='Δ RMS (between volumes)')
    plt.plot(Mrms[:, 0], marker='o', linestyle='-', color='blue', alpha=0.6, label='Abs RMS')

    plt.title(f"{title_prefix}Movement RMS Over Time")
    plt.xlabel('Volume Index')
    plt.ylabel('mm')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out)
    plt.close()

    print(f"  ✅ Saved: {out}")
    return out



def pct_change(arr):
    """Percent change relative to the first volume."""
    arr = np.array(arr, dtype=float)
    return (arr / arr[0] - 1) * 100


def extract_b0s(dwi_path, bval_path, bvec_path, out_dir, b0_thresh=50):
    """Extract b0 volumes from a 4-D NIfTI and save them. Returns output path."""
    bvals = np.loadtxt(bval_path)
    b0_idx = np.where(bvals <= b0_thresh)[0]

    img  = nib.load(dwi_path)
    data = img.get_fdata()

    b0_data = data[..., b0_idx]
    os.makedirs(out_dir, exist_ok=True)

    basename = os.path.basename(dwi_path).replace(".nii.gz", "").replace(".nii", "")
    out_path = os.path.join(out_dir, f"{basename}_b0s.nii.gz")
    nib.save(nib.Nifti1Image(b0_data, img.affine, img.header), out_path)
    return out_path


def mean_in_mask(nii_path, mask):
    """Return per-volume mean inside mask, NaNs → 0."""
    data = nib.load(nii_path).get_fdata()
    data[np.isnan(data)] = 0
    return np.array([data[..., i][mask].mean() for i in range(data.shape[-1])])


def plot_signal_drift(pre, post, bval, bvec, mask, out, subjid="", vlines=(), ylim=None, keep_b0s=False):
    """
    Plot b0 signal drift before / after correction.

    pre, post : pre- / post-correction DWI NIfTI paths
    bval, bvec: .bval and .bvec / .eddy_rotated_bvecs paths
    mask      : brain mask NIfTI path
    out       : output path of the figure (e.g. /path/fig.png)
    subjid    : label used in the title and legend
    vlines    : x positions of vertical reference lines, e.g. (21, 42)
    ylim      : optional (ymin, ymax), e.g. (-3, 3)
    keep_b0s  : if False, the temporary extracted-b0 folder is deleted at the end
    """
    import nibabel as nib 
    import shutil 
    
    tmpdir = os.path.join(os.path.dirname(os.path.abspath(out)), "tmp_b0s")

    # Load mask
    mask_data = nib.load(mask).get_fdata().astype(bool)

    # Extract b0s for pre and post
    print(f"Extracting b0s  PRE  → {pre}")
    pre_b0s = extract_b0s(pre, bval, bvec, tmpdir)

    print(f"Extracting b0s  POST → {post}")
    post_b0s = extract_b0s(post, bval, bvec, tmpdir)

    # Mean signal per b0 volume
    pre_means  = mean_in_mask(pre_b0s,  mask_data)
    post_means = mean_in_mask(post_b0s, mask_data)

    print(f"  PRE  b0 volumes : {len(pre_means)}")
    print(f"  POST b0 volumes : {len(post_means)}")

    # Percent change relative to first volume
    pre_pc  = pct_change(pre_means)
    post_pc = pct_change(post_means)

    # ── Plot ──
    fig, ax = plt.subplots(figsize=(25, 5))

    ax.plot(np.arange(len(pre_pc)), pre_pc,
            marker="o", linewidth=2, markersize=4,
            color="#0E141F", linestyle="-",
            label=f"{subjid}  pre-correction")

    ax.plot(np.arange(len(post_pc)), post_pc,
            marker="^", linewidth=2, markersize=4,
            color="#C44E52", linestyle=":",
            label=f"{subjid}  post-correction")

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.6)

    for x in vlines:
        ax.axvline(x=x, color="gray", linestyle="--", linewidth=1, alpha=0.7)

    ax.set_xlabel("b0 Volume index", fontsize=13)
    ax.set_ylabel("Signal change (%)", fontsize=13)
    if ylim is not None:
        ax.set_ylim(ylim)
    ax.set_title(
        f"{subjid} — b0 Signal Drift  |  Pre vs Post correction\n"
        f"Normalised to first volume",
        fontsize=14
    )
    ax.legend(fontsize=10, framealpha=0.9, loc="upper left",
              bbox_to_anchor=(1.01, 1), borderaxespad=0)
    ax.grid(True, alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    plt.savefig(out, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ Saved: {out}")

    if not keep_b0s:
        shutil.rmtree(tmpdir, ignore_errors=True)

    return {"pre_pc": pre_pc, "post_pc": post_pc}




def do_tensor_plot(scalar_maps, outdir, outpng):
    """
    Read a scalar map (e.g. MD) and create a slicesdir-like collage plus a
    histogram of voxel intensities. Only voxels > 0 and slices with more
    than 100 nonzero voxels are used. Intensity range: 1st-99th percentile.
    """
    scalar, affine = load_nifti(scalar_maps)
    data = np.nan_to_num(scalar)

    step = 2  # <------ change the number of slices here
    outpath = os.path.join(outdir, "Tensor_png")
    os.makedirs(outpath, exist_ok=True)

    slice_idx = [i for i in range(0, data.shape[2], step)
                 if np.count_nonzero(data[:, :, i]) > 100]
    if not slice_idx:
        print("⚠️ No valid slices found (less than 100 nonzero voxels per slice).")
        return

    slices = [data[:, :, i] for i in slice_idx]
    nonzero_data = data[data > 0]
    vmin, vmax = np.percentile(nonzero_data, [1, 99])  # robust scaling

    # collage set up
    n_slices = len(slices)
    cols = 6
    rows = math.ceil(n_slices / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2), facecolor="white")
    axes = np.atleast_1d(axes).ravel()

    for i in range(rows * cols):
        ax = axes[i]
        if i < n_slices:
            ax.imshow(slices[i].T, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
            ax.set_title(f"z={slice_idx[i]}", fontsize=8)
        ax.axis("off")

    plt.tight_layout(pad=0.5)
    out_file_slices = os.path.join(outpath, f"{outpng}_slices.png")
    plt.savefig(out_file_slices, bbox_inches="tight", pad_inches=0, dpi=800)
    plt.close()

    # histogram of voxel values
    plt.figure(figsize=(8, 6))
    plt.hist(nonzero_data, bins=5000, alpha=0.6, color="teal", density=True)
    plt.xlabel("DWI idx")
    plt.ylabel("Frequency")
    plt.title("MD")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    out_file_hist = os.path.join(outpath, f"{outpng}_hist.png")
    plt.savefig(out_file_hist, bbox_inches="tight", pad_inches=0, dpi=800)
    plt.close()

