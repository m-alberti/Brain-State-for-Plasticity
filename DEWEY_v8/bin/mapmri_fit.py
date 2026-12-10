import os
import numpy as np

from dipy.io.image import load_nifti, save_nifti
from dipy.core.gradients import gradient_table
from dipy.io.gradients import read_bvals_bvecs
from dipy.reconst import mapmri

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
        if qa:
            outpng = f"{base}_{name}"
            Helpers.do_HomeMadeSlicesDir(out_path, out_dir, outpng)
            Helpers.do_tensor_plot(out_path, out_dir, outpng)

    return saved


def run_MAPmri(dwi, mask, bvec, bval, output,
            radial_order = 6,
            laplacian_weighting = 0.2,
            laplacian_regularization=True,
            global_constraints=True,
            positivity_constraint=True, qa=True):
    """
    MAP-MRI model

    dwi, mask, bvec, bval : paths to the input files (mask = brain mask)
    output                : prefix (directory + basename), e.g. /out/sub-01_ses-01_AP
    radial_order          : radial order of the MAP-MRI basis (6 -> 50 coefficients)
    laplacian_weighting   : Laplacian regularization weight (float, "GCV", or array of weights for GCV)
    laplacian_regularization : use Laplacian regularization in the first model
    global_constraints    : global positivity in the second model
    positivity_constraint : use positivity constraint on the diffusion propagator
    qa                    : create the QA pictures

    Returns {map_name: path_to_saved_nifti}.

    First, we must select the method of regularization and/or constraining the basis fitting.

    laplacian_regularization=True makes it use Laplacian regularization [3]. This method essentially reduces spurious oscillations in the reconstruction by minimizing the Laplacian of the fitted signal. Several options can be given to select the regularization weight:

            laplacian_weighting="GCV" uses generalized cross-validation [4] to find an optimal weight.

            laplacian_weighting=0.2 for example would omit the GCV and just set it to 0.2 (found to be reasonable in HCP data [3]).

            laplacian_weighting=np.array(weights) would make the GCV use a custom range to find an optimal weight.

    positivity_constraint=True makes it use a positivity constraint on the diffusion propagator. This method constrains the final solution of the diffusion propagator to be positive either globally [2] or at a set of discrete points [1], since negative values should not exist.

            Setting global_constraints=True enforces positivity everywhere. With the setting global_constraints=False positivity is enforced on a grid determined by pos_grid and pos_radius.

    Both methods do a good job of producing viable solutions to the signal fitting in practice. The difference is that the Laplacian regularization imposes smoothness over the entire signal, including the extrapolation beyond the measured signal.
    In practice this may result in, but does not guarantee, positive solutions of the diffusion propagator. The positivity constraint guarantees a positive solution which in general results in smooth solutions, but does not guarantee it.

    """
    # ---- Load data ----
    print("\nLoading data...")
    data, affine = load_nifti(dwi)
    brain = load_nifti(mask)[0] > 0

    bvals, bvecs = read_bvals_bvecs(bval, bvec)
    # TODO: pass big_delta=..., small_delta=... if known, otherwise RTOP/RTAP/RTPP/MSD/QIV
    # are in arbitrary units (fine for within-protocol comparisons only)
    gtab = gradient_table(bvals, bvecs)

    print(f"  DWI shape : {data.shape}")
    print(f"  Mask shape: {brain.shape}")
    print(f"  b-values  : {np.unique(bvals)}")

    data = np.nan_to_num(data, nan=0.0)

    saved = {}

    # ---- MAP-MRI ----
    print("\nFitting MAP-MRI  model...")

    # Laplacian regularization + positivity
    map_model = mapmri.MapmriModel(
        gtab,
        radial_order=radial_order,
        laplacian_regularization=laplacian_regularization,
        laplacian_weighting=laplacian_weighting,
        positivity_constraint=positivity_constraint,
        anisotropic_scaling=True,
        bval_threshold=2000)

    map_fit = map_model.fit(data, mask=brain)

    # Constrained approach - laplacian off:
    map_model_plus = mapmri.MapmriModel(
        gtab,
        radial_order=radial_order,
        positivity_constraint=positivity_constraint,
        global_constraints=global_constraints,
        anisotropic_scaling=True,
        bval_threshold=2000)

    map_fit_plus = map_model_plus.fit(data, mask=brain)

    metrics_mapmri = {
        "msd_map-mri": map_fit.msd(),
        "rtop_map-mri": map_fit.rtop(),
        "rtap_map-mri": map_fit.rtap(),
        "rtpp_map-mri": map_fit.rtpp(),
        "qiv_map-mri": map_fit.qiv(),
        "ng_map-mri": map_fit.ng(),
        # -----------------------------------------
        "msd_map-mri_plus": map_fit_plus.msd(),
        "rtop_map-mri_plus": map_fit_plus.rtop(),
        "rtap_map-mri_plus": map_fit_plus.rtap(),
        "rtpp_map-mri_plus": map_fit_plus.rtpp(),
        "qiv_map-mri_plus": map_fit_plus.qiv(),
        "ng_map-mri_plus": map_fit_plus.ng(),
    }

    print("Saving MAP-MRI maps:")
    saved.update(_save_and_qa(metrics_mapmri, output, affine, qa))

    print(f"\nDone: {os.path.basename(output)}.\n")
    return saved