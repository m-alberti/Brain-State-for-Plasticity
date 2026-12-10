import os
import numpy as np

from dipy.io.image import load_nifti, save_nifti
from dipy.core.gradients import gradient_table
from dipy.io.gradients import read_bvals_bvecs
from dipy.reconst.force import FORCEModel

from bin import Helpers

# NOTE: Helpers is used below but was never imported in the original file.
# Import it from wherever it lives in your project, e.g.:
# import Helpers


def _save_and_qa(metrics, output, affine, qa=True):
    """Save each map as NIfTI and (optionally) make the QA pictures."""
    out_dir = os.path.dirname(output) or "."
    base = os.path.basename(output)
    saved = {}
    for name, vol in metrics.items():
        out_path = f"{output}_{name}.nii.gz"
        save_nifti(out_path, np.nan_to_num(vol, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32), affine)
        print(f"  {out_path}")
        saved[name] = out_path
        # QA pictures only make sense for 3D maps (skip 4D ones like fracs / predicted_signal)
        if qa and np.ndim(vol) == 3:
            outpng = f"{base}_{name}"
            Helpers.do_HomeMadeSlicesDir(out_path, out_dir, outpng)
            Helpers.do_tensor_plot(out_path, out_dir, outpng)

    return saved


def run_Force(dwi, mask, bvec, bval, output, qa=True):
    """
    FORCE model

    dwi, mask, bvec, bval : paths to the input files (mask = brain mask)
    output                : prefix (directory + basename), e.g. /out/sub-01_ses-01_AP
    qa                    : create the QA pictures (3D maps only)

    Returns {map_name: path_to_saved_nifti}.
    """
    # ---- Load data ----
    print("\nLoading data...")
    data, affine = load_nifti(dwi)
    brain = load_nifti(mask)[0] > 0

    bvals, bvecs = read_bvals_bvecs(bval, bvec)
    gtab = gradient_table(bvals, bvecs)

    print(f"  DWI shape : {data.shape}")
    print(f"  Mask shape: {brain.shape}")
    print(f"  b-values  : {np.unique(bvals)}")

    data = np.nan_to_num(data, nan=0.0)

    saved = {}

    # ---- FORCE ----
    print("\nFitting FORCE  model...")

    force = FORCEModel(
            gtab,
            n_neighbors=50,
            use_posterior=False,
            verbose=True,
        )

    force.generate(
            num_simulations=500000,
            num_cpus=-1,
            verbose=True,
            use_cache=False,
        )

    force_fit = force.fit(data, mask=brain, n_jobs=-1, verbose=True)

    metrics_force = {
        "FAf": force_fit.fa,
        "MDf": force_fit.md,
        "Akf": force_fit.ak,
        "MKf": force_fit.mk,
        "fracs": force_fit.fracs,
        "predicted_signal": force_fit.predicted_signal,
        "voxel-averaged_microFA": force_fit.ufa_voxel,
        "wm_fraction": force_fit.wm_fraction,
        "gm_fraction": force_fit.gm_fraction,
        "csf_fraction": force_fit.csf_fraction,
        "dispersion": force_fit.dispersion,
        "ndensity": force_fit.nd,
        "uncertainty": force_fit.uncertainty,
        "ambiguity": force_fit.ambiguity,
    }

    print("Saving FORCE  maps:")
    saved.update(_save_and_qa(metrics_force, output, affine, qa))

    print(f"\nDone: {os.path.basename(output)}.\n")
    return saved