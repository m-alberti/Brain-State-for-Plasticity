import os
import shutil
import subprocess

import amico
from bin import Helpers


def _amico_result_dir(out_dir: str, prefix: str) -> str:
    """Return the path AMICO creates: <out_dir>/AMICO/NODDI_<prefix>/"""
    return os.path.join(out_dir, "AMICO", f"NODDI_{prefix}")


def _rename_outputs(amico_result_dir, out_dir, prefix, suffixes):
    """Move AMICO fit_*.nii.gz to <out_dir>/<prefix>_*.nii.gz."""
    saved = {}
    for suffix in suffixes:
        src = os.path.join(amico_result_dir, f"fit_{suffix}.nii.gz")
        dst = os.path.join(out_dir, f"{prefix}_{suffix}.nii.gz")
        shutil.move(src, dst)
        print(f"  saved → {dst}")
        saved[suffix] = dst
    return saved


def run_NODDI(dwi, mask, bvec, bval, output,
              dPar=0.0011, dIso=0.003, bStep=0, b0_thr=0,
              replace_bad_voxels=0.0, no_nrmse=False, no_modulated=False,
              remove_amico_dir=False):
    """
    NODDI scalar map estimation with AMICO.

    dwi, mask, bvec, bval : paths to the input files
    output                : path + prefix, e.g. /out/sub-01_ses-01_AP
    dPar                  : intrinsic parallel diffusivity [mm²/s] (GM ≈ 0.0011, WM ≈ 0.0017)
    dIso                  : isotropic (CSF) diffusivity [mm²/s]
    bStep                 : b-value rounding step for the scheme file (0 = no rounding)
    b0_thr                : b-value threshold to identify b0 volumes
    replace_bad_voxels    : value used to replace bad voxels in AMICO
    no_nrmse              : disable NRMSE computation (faster)
    no_modulated          : disable saving of the modulated maps
    remove_amico_dir      : delete the <out_dir>/AMICO/ folder after renaming

    Outputs: <prefix>_NDI, _ODI, _FWF, _dir, _NRMSE, _NDI_modulated, _ODI_modulated (.nii.gz)
    Returns a dict {map_name: path}.
    """
    # ---- Resolve paths ----
    inDWIs  = os.path.abspath(dwi)
    in_mask = os.path.abspath(mask)
    in_bvec = os.path.abspath(bvec)
    in_bval = os.path.abspath(bval)

    out_dir    = os.path.abspath(os.path.dirname(output))
    out_prefix = os.path.basename(output)
    schemefile = os.path.join(out_dir, "NODDI_protocol.scheme")

    os.makedirs(out_dir, exist_ok=True)

    # ---- Sanity checks ----
    for label, path in [("DWI", inDWIs), ("mask", in_mask),
                        ("bvec", in_bvec), ("bval", in_bval)]:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{label} file not found: {path}")

    print("=" * 60)
    print(f"  NODDI fitting — {out_prefix}")
    print("=" * 60)
    print(f"  Input DWI   : {inDWIs}")
    print(f"  Mask        : {in_mask}")
    print(f"  BVECs       : {in_bvec}")
    print(f"  BVALs       : {in_bval}")
    print(f"  Output dir  : {out_dir}")
    print(f"  Prefix      : {out_prefix}")
    print(f"  dPar        : {dPar} mm²/s")
    print(f"  dIso        : {dIso} mm²/s")
    print("=" * 60)

    # ---- Binarise mask (AMICO / DIPY requirement) ----
    print("\nBinarising mask...")
    subprocess.run(f"fslmaths {in_mask} -bin {in_mask}", shell=True, check=True)

    # ---- AMICO setup ----
    amico.setup()
    ae = amico.Evaluation()
    ae.set_config("doComputeNRMSE",      not no_nrmse)
    ae.set_config("doSaveModulatedMaps", not no_modulated)

    # ---- AMICO requires CWD = output directory (restored at the end) ----
    old_cwd = os.getcwd()
    os.chdir(out_dir)
    try:
        # Build scheme file
        print("\nBuilding scheme file...")
        amico.util.fsl2scheme(in_bval, in_bvec, schemefile, bStep=bStep)

        # Load data
        print("Loading DWI data into AMICO...")
        ae.load_data(inDWIs, schemefile, mask_filename=in_mask,
                     replace_bad_voxels=replace_bad_voxels, b0_thr=b0_thr)

        # Configure NODDI model
        ae.set_model("NODDI")
        ae.model.dPar = dPar
        ae.model.dIso = dIso

        # Fit
        print("Generating kernels...")
        ae.generate_kernels(regenerate=True)
        ae.load_kernels()

        print("Fitting NODDI model...")
        ae.fit()
        ae.save_results(path_suffix=out_prefix)

        # Rename outputs
        NODDI_suffixes = ["dir", "FWF", "NDI", "NRMSE", "ODI"]
        if not no_modulated:
            NODDI_suffixes += ["NDI_modulated", "ODI_modulated"]
        if no_nrmse:
            NODDI_suffixes.remove("NRMSE")

        amico_result_dir = _amico_result_dir(out_dir, out_prefix)

        print("\nRenaming AMICO outputs...")
        saved = _rename_outputs(amico_result_dir, out_dir, out_prefix, NODDI_suffixes)

        if remove_amico_dir:
            shutil.rmtree(os.path.join(out_dir, "AMICO"), ignore_errors=True)
    finally:
        os.chdir(old_cwd)

    print(f"\nDone: {out_prefix}\n")
    return saved