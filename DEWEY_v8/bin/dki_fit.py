import os
import numpy as np

from dipy.io.image import load_nifti, save_nifti
from dipy.core.gradients import gradient_table
from dipy.io.gradients import read_bvals_bvecs
import dipy.reconst.msdki as msdki
import dipy.reconst.dki as dki_module
import sys
import subprocess
from bin import Helpers


#
#
## COMPUTE DKI, MSDKI
#
#

def _save_and_qa(metrics, output, affine):
    """Save each map as NIfTI and make the QA pictures."""
    from bin import Helpers
    out_dir = os.path.dirname(output)
    base = os.path.basename(output)
    for name, vol in metrics.items():
        out_path = f"{output}_{name}.nii.gz"
        save_nifti(out_path, vol.astype(np.float32), affine)
        print(f"  {out_path}")

        outpng = f"{base}_{name}"   # basename only -> PNGs go into the subfolders
        Helpers.do_HomeMadeSlicesDir(out_path, out_dir, outpng)
        Helpers.do_tensor_plot(out_path, out_dir, outpng)


def run_DKI(dwi, mask, bvec, bval, output, dki_fit_method="WLS"):
    """
    dwi, mask, bvec, bval : paths to the input files
    output                : prefix (directory + basename), e.g. /out/sub-01_ses-01_AP
    dki_fit_method        : "OLS", "WLS", "UWLS", "NLLS" or "CWLS"
    """
    # ---- Load data ----
    print("\nLoading data...")
    data, affine = load_nifti(dwi)
    mask_data, _ = load_nifti(mask)
    mask_data = (mask_data > 0).astype(np.uint8)

    bvals, bvecs = read_bvals_bvecs(bval, bvec)
    gtab = gradient_table(bvals, bvecs)

    print(f"  DWI shape : {data.shape}")
    print(f"  Mask shape: {mask_data.shape}")
    print(f"  b-values  : {np.unique(bvals)}")

    data = np.nan_to_num(data, nan=0.0)

    # ---- MSDKI ----
    print("\nFitting MSDKI model...")
    msdki_fit = msdki.MeanDiffusionKurtosisModel(gtab).fit(data, mask=mask_data)
    metrics_msdki = {
        "MSD": msdki_fit.msd,
        "MSK": msdki_fit.msk,
        # "SMT2f":   msdki_fit.smt2f,
        # "SMT2Di":  msdki_fit.smt2di,
        # "SMT2uFA": msdki_fit.smt2uFA,
    }
    print("Saving MSDKI maps:")
    _save_and_qa(metrics_msdki, output, affine)

    # ---- DKI ----
    print(f"\nFitting DKI model (method={dki_fit_method})...")
    dki_fit = dki_module.DiffusionKurtosisModel(
        gtab, fit_method=dki_fit_method
    ).fit(data, mask=mask_data)
    metrics_dki = {
        "MK":  dki_fit.mk(0, 3),   # mean kurtosis, clipped to [0, 3]
        "AK":  dki_fit.ak(0, 3),   # axial kurtosis, clipped to [0, 3]
        "RK":  dki_fit.rk(0, 3),   # radial kurtosis, clipped to [0, 3]
        "KFA": dki_fit.kfa,        # kurtosis fractional anisotropy
        "MDk": dki_fit.md,
        "FAk": dki_fit.fa,
    }
    print("Saving DKI maps:")
    _save_and_qa(metrics_dki, output, affine)

    print(f"\nDone: {os.path.basename(output)}.\n")