import os
import subprocess
import numpy as np
import nibabel as nib
from nilearn import image

from config import config


def _run(cmd):
    subprocess.run(cmd, shell=True, check=True)


def smooth_map(map_in, out_dir, fwhm=6, mask=None):
    """
    Gaussian smoothing of a NIfTI map, with the kernel size in mm (FWHM).

    map_in  : path to the input map (.nii or .nii.gz)
    out_dir : folder where the smoothed map is saved
    fwhm    : kernel size in mm (e.g. 4 or 6)
    mask    : optional brain mask path (same space as the map). If given, the smoothing is
              normalised inside the mask, so edge voxels are not diluted by the zeros outside.
    Returns the path of the smoothed map.
    """
    os.makedirs(out_dir, exist_ok=True)

    base = os.path.basename(map_in)
    for ext in (".nii.gz", ".nii"):
        if base.endswith(ext):
            base = base[:-len(ext)]
            break
    map_out = os.path.join(out_dir, f"{base}_smooth-{fwhm}mm.nii.gz")

    print(f"smoothing {map_in} FWHM = {fwhm} mm")
    if mask is None:
        smoothed = image.smooth_img(map_in, fwhm=fwhm)
    else:
        img = nib.load(map_in)
        mask_data = (nib.load(mask).get_fdata() > 0).astype(float)
        data = np.nan_to_num(img.get_fdata()) * mask_data
        num = image.smooth_img(nib.Nifti1Image(data, img.affine), fwhm=fwhm).get_fdata()
        den = image.smooth_img(nib.Nifti1Image(mask_data, img.affine), fwhm=fwhm).get_fdata()
        out = np.zeros_like(num)
        out[den > 0.01] = num[den > 0.01] / den[den > 0.01]
        smoothed = nib.Nifti1Image(out * mask_data, img.affine)

    nib.save(smoothed, map_out)
    return map_out


def Coreg_Scalar(subjid, AP, map_in, smoothing=True, kernel=6, goMNI=True, goHCPex=True,
          T1w_to_HCPex=False, T1w_to_MNI=False, interp="BSpline", anat_session="ses-02"):
    """
    subjid       : subject and session index, e.g. "sub-01_ses-01"
    AP           : set (either A, B, C or ABC)
    map_in       : path to the input map (in dwi space, unless T1w_to_* is True)
    T1w_to_MNI / T1w_to_HCPex : set to True if map_in is already in T1w space
    interp       : antsApplyTransforms interpolation (BSpline, Linear, NearestNeighbor for masks)
    anat_session : session that contains the anatomy (in SWEEP2 anat is only in ses-02)

    Folder structure assumed:
    sub-x / ses-0n / anat / resample-2mm, mni-registration ...
    """
    prj_path = config.prj_path
    MNI_BRAIN = config.MNI_BRAIN
    HCPEX_BRAIN = config.HCPEX_BRAIN

    id_, session = subjid.split("_")     # e.g. "sub-01", "ses-01"

    # ── Anatomy / MNI references ──
    anat = os.path.join(prj_path, "derivatives", id_, anat_session, "anat")
    T1w_brain_2mm = os.path.join(anat, "resample-2mm", f"{id_}_desc-brain_t1w_2mm.nii")

    # FSL MNI152
    t1w2MNI = os.path.join(anat, "mni-registration", f"{id_}_{anat_session}_desc-nonlin1warp_xfm.nii.gz")
    t1w2MNI_lin = os.path.join(anat, "mni-registration", f"{id_}_{anat_session}_desc-nonlin0genericaffine_xfm.mat")

    # HCPex
    t1w2HCPex = os.path.join(anat, "mni-registration", f"{id_}_{anat_session}_HCPex-nonlin1Warp.nii.gz")
    t1w2HCPex_lin = os.path.join(anat, "mni-registration", f"{id_}_{anat_session}_HCPex-nonlin0GenericAffine.mat")

    # ── dMRI references ──
    derivatives = os.path.join(prj_path, "derivatives", id_, session, "dwi")
    index = os.path.join(derivatives, "index")
    coreg = os.path.join(derivatives, "coreg")
    os.makedirs(coreg, exist_ok=True)

    FA2t1w_prefix = os.path.join(coreg, f"{subjid}_{AP}_FA2t1w_")      # ANTs appends 0GenericAffine.mat
    FA2t1w_matrix = FA2t1w_prefix + "0GenericAffine.mat"

    # ── compute FA -> T1w if the input is in dwi space for at least one requested target ──
    need_FA2t1w = (goMNI and not T1w_to_MNI) or (goHCPex and not T1w_to_HCPex)

    if need_FA2t1w and not os.path.exists(FA2t1w_matrix):
        dMRI_reference = os.path.join(index, "Tensor", "FA_ref.nii")
        if not os.path.exists(dMRI_reference):
            raise FileNotFoundError(f"ERROR: {dMRI_reference} not found, run dtifit before this step")
        _run(f"antsRegistrationSyN.sh -d 3 -f {T1w_brain_2mm} -m {dMRI_reference} -o {FA2t1w_prefix} -t a -n 10")

    # ── targets ──
    targets = []
    if goMNI:
        targets.append(("MNI", t1w2MNI, t1w2MNI_lin, MNI_BRAIN, T1w_to_MNI))
    if goHCPex:
        targets.append(("HCPex", t1w2HCPex, t1w2HCPex_lin, HCPEX_BRAIN, T1w_to_HCPex))

    base = os.path.basename(map_in)
    for ext in (".nii.gz", ".nii"):
        if base.endswith(ext):
            base = base[:-len(ext)]
            break

    outputs = []
    
    for name, warp, affine, ref, in_t1w in targets:
        out_dir = os.path.join(derivatives, f"index2{name}")
        os.makedirs(out_dir, exist_ok=True)
        map_out = os.path.join(out_dir, f"{base}_{name}.nii.gz")

        needed = [map_in, warp, affine, ref] if in_t1w else [map_in, warp, affine, ref, FA2t1w_matrix]
        missing = [f for f in needed if not os.path.exists(f)]
        if missing:
            raise FileNotFoundError(f"ERROR: missing files for {subjid} - {AP} to {name}: {missing}")

        print("=================================================")
        print(f"Coreg {subjid} - {AP} to {name} space")
        print("=================================================")
        print(f" Input map          : {map_in}")
        print(f" Output map         : {map_out}")
        print("=================================================")

        # transforms are listed in the order ANTs expects: last listed = applied first
        transforms = f"--transform {warp} --transform {affine}"
        if not in_t1w:
            transforms += f" --transform {FA2t1w_matrix}"
        _run(f"antsApplyTransforms -d 3 -e 0 -i {map_in} -n {interp} {transforms} -r {ref} -o {map_out} -v")

        if smoothing:
            map_out = smooth_map(map_out, os.path.join(out_dir, "Smoothing"), fwhm=kernel)

        outputs.append(map_out)

    return outputs