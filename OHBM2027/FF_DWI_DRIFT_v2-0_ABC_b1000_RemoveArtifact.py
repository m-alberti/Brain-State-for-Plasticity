"""
SET UP lib. and main flags
---------------------------------------------
DEBUGGING / LOGGING FLAGS
"""
import subprocess
import os
import subprocess
from nilearn import plotting
from nilearn.image import math_img, get_data
import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.image import concat_imgs, iter_img
import matplotlib.pyplot as plt
from nilearn.plotting import plot_design_matrix, show
import tempfile
from joblib import Parallel, delayed
from nilearn.glm import threshold_stats_img
from nilearn.glm.second_level import SecondLevelModel
from nilearn.plotting import plot_design_matrix, show
import os, time

subprocess.run(f'clear')


### set path for fsl and freesurfer
fsl_path=r"/usr/local/fsl"

### set path to reference images 
# 1mm 
refT11mm=r"/usr/local/fsl/data/standard/MNI152_T1_1mm.nii.gz"                             # MNI 1mm image 
refT11mmBrain=r"/usr/local/fsl/data/standard/MNI152_T1_1mm_brain.nii.gz"              # MNI 1mm brain extraction

# refT11mmBrainMask = "$fsl_path/data/standard/MNI152_T1_1mm_brain_mask_dil.nii.gz"   # for T1 and T2, _dil to be conservative with final brain mask
refT11mmBrainMask=r"/usr/local/fsl/data/standard/MNI152_T1_1mm_brain_mask.nii.gz"        # for T1 and T2, _dil to be conservative with final brain mask
refT11mmBrainMaskTight=r"/usr/local/fsl/data/standard/MNI152_T1_1mm_brain_mask.nii.gz"

# 2mm 
refT12mm=r"/usr/local/fsl/data/standard/MNI152_T1_2mm.nii.gz"                         # MNI 2mm T1 image 
refT12mmBrain=r"/usr/local/fsl/data/standard/MNI152_T1_2mm_brain.nii.gz"                 # MNI 2mm brain extraction
refT12mmBrainMask=r"/usr/local/fsl/data/standard/MNI152_T1_2mm_brain_mask_dil.nii.gz"     # for T1 and T2, _dil to be conservative with final brain mask

### path to ANTs templates - Usefull only fot T1w preprocessing
ants_template_path=r"/home/malberti/Unix_Folders/MRI_templates/OASIS30ANTs"
ants_template=r"tpl-OASIS30ANTs_res-01_desc-brain_T1w.nii.gz"
ants_prior=r"tpl-OASIS30ANTs_res-01_label-brain_probseg.nii.gz" 

## SET WORKING DIRECTORY
prj_path=r"/home/malberti/Unix_Folders/SWEEP2" # main BIDS path /home/malberti/Unix_Folders/Sweep/Pilot/SW005
project="sub-" #Common name for folders and files, for example all my sweep files are named as "sw001_ss1_dwi_AP.nii || sw001_ss1_T1w.nii"
script=r'/home/malberti/Unix_Folders/SWEEP2/Script'

sessions=["ses-01", "ses-02"] #same with potatoes THE SCRIPT ASSUMES THAT SESSIONS FOLDER ARE NAMED AS 'ses-0*'  #Number 1, sess1 checl 

METRICS = {
    "Tensor":   ["FA", "MD"],
  #  "Kurtosis": ["MK", "kMD", "kFA"],
  #  "NODDI":    ["NDI", "ODI", "FWF"],
} 

# Select oder of AP and PAs - Relatative to SWEEP2
APs=["ABC"]

vps = [i for i in range(0,44) if i not in [32]] 
sessions = ["ses-01", "ses-02"]

# Direction SET
vp_ABC=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 39, 40, 41, 43]
vp_BCA=[18, 19, 20, 21, 23, 24, 22, 25, 26, 27, 28, 29, 30, 31, 33, 34, 35, 36, 37, 38, 42]

TEMPLATE = r"/usr/local/fsl/data/standard/MNI152_T1_2mm_brain.nii.gz"
TEMPLATE_MASK = r"/usr/local/fsl/data/standard/MNI152_T1_2mm_brain_mask.nii.gz"

KERNEL = []
SMOOTHING = "6mm"
l2fwhm = [1.69865806, 2.54798709]   # KERNEL 4 mni space smoothing in mm l2fwhm=(4 6)

SHELLs = [0, 500, 1000, 1500, 2000, 2800]
PRJ_path = r"/home/malberti/Unix_Folders/SWEEP2"
TMP_ROOT = r"/data_hdd/malberti/SWEEP2" #"/mnt/DATA/malberti"
NP_JOB = 10
N_volume = 96                                     # number of volumes in the *_b1000.nii.gz files
# Consider the b1000 only:
AP = "ABC"
results = np.full((N_volume, 3), np.nan)        # columns: volumes removed | mean z | n significant voxels
results_csv = os.path.join(TMP_ROOT, f"zscore_vs_removed_volumes_ABC_b1000_alt_mask.csv")
TEMPLATE = r"/usr/local/fsl/data/standard/MNI152_T1_2mm_brain.nii.gz"
TEMPLATE_MASK = r"/usr/local/fsl/data/standard/MNI152_T1_2mm_brain_mask.nii.gz"
TEMPLATE_MASK_ant=r"/home/malberti/Unix_Folders/SWEEP2/MNI152_T1_2mm_brain_mask_ant_alt.nii.gz"  
TEMPLATE_MASK_post=r"/home/malberti/Unix_Folders/SWEEP2/MNI152_T1_2mm_brain_mask_post_alt.nii.gz"
NTHR = 24

def REMOVE_volumes_PlutDTIFIT_and_COREG_SMOOTH(DWIs_in, bvecs, bvals,
                                                tmp, session_tmp,
                                                subjid, vol_idx, AP,
                                                t1w2MNI, t1w2MNI_lin, MASK, vol_tot,
                                                b_target=1000, b_tol=50):

    DWIs_Shortened = DWIs_in #os.path.join(tmp, f"{subjid}_{vol_idx}_{AP}.nii.gz")
    bvecs_Shortened = bvecs #os.path.join(tmp, f"{subjid}_{vol_idx}_{AP}.bvec")
    bvals_Shortened = bvals #os.path.join(tmp, f"{subjid}_{vol_idx}_{AP}.bval")
    DWIs_Cut = os.path.join(tmp, f"{subjid}_{vol_idx}_{AP}_cut.nii.gz")      # separate output: never overwrite the input
    bvecs_Cut = os.path.join(tmp, f"{subjid}_{vol_idx}_{AP}_cut.bvec")
    bvals_Cut = os.path.join(tmp, f"{subjid}_{vol_idx}_{AP}_cut.bval")
    dti_out = os.path.join(tmp, f"{subjid}_{vol_idx}_{AP}")
    MD = os.path.join(tmp, f"{subjid}_{vol_idx}_{AP}_MD.nii")             # dtifit writes <base>_MD.nii.gz
    MD2MNI = os.path.join(tmp, f"{subjid}_{vol_idx}_{AP}_MD2MNI.nii")
    MD2MNI6mm = os.path.join(session_tmp, f"{subjid}_{vol_idx}_{AP}_MD2MNI6mm.nii")

    # keep only b0 + b1000
    bvals_all = np.loadtxt(bvals_Shortened).flatten()
    # drop the first vol_idx b=1000 volumes, always keep the b0s (dtifit needs them)
    b1000_idx = np.where(np.abs(bvals_all - b_target) <= b_tol)[0]
    
    if len(b1000_idx) - vol_idx < 6:
        raise ValueError(f"{subjid}: cutoff {vol_idx} leaves only {len(b1000_idx) - vol_idx} b=1000 volumes (need >= 6 for a tensor). Lower the range in the Parallel call.")
    
    dropped = set(b1000_idx[:vol_idx].tolist())
    keep = ",".join(str(i) for i in range(len(bvals_all)) if i not in dropped)

    # Compute MD
    subprocess.run(f"mrconvert {DWIs_Shortened} {DWIs_Cut} -fslgrad {bvecs_Shortened} {bvals_Shortened} -export_grad_fsl {bvecs_Cut} {bvals_Cut} -coord 3 {keep} -force -nthreads {NTHR}", shell=True, check=True)
    subprocess.run(f"mrinfo {DWIs_Cut}", shell=True, check=True)

    subprocess.run(f"dtifit -k {DWIs_Cut} -o {dti_out} -m {MASK} -r {bvecs_Cut} -b {bvals_Cut}", shell=True, check=True)

    # coreg MD (ANTs applies transforms last-to-first: warp listed first, affine second)
    subprocess.run(f"antsApplyTransforms -d 3 -e 0 -i {MD} -r {TEMPLATE} -o {MD2MNI} -n Linear --transform {t1w2MNI} --transform {t1w2MNI_lin}", shell=True, check=True)

    # smooth MD (normalised smoothing inside the mask)
    tmp1 = os.path.join(tmp, "tt1.nii")
    tmp2 = os.path.join(tmp, "tt2.nii")
    subprocess.run(f"fslmaths {MD2MNI} -mas {TEMPLATE_MASK} -s {l2fwhm[1]} -mas {TEMPLATE_MASK} {tmp1}", shell=True, check=True)
    subprocess.run(f"fslmaths {TEMPLATE_MASK} -s {l2fwhm[1]} -mas {TEMPLATE_MASK} {tmp2}", shell=True, check=True)
    subprocess.run(f"fslmaths {tmp1} -div {tmp2} {MD2MNI6mm}", shell=True, check=True)

    print(f"Completed: {MD2MNI6mm} | Volumes removed: {vol_idx}|{vol_tot}")

#-----------------------


def GLM_matrix(vps=vps, plot=False):
    ## Nilearn paired design - https://nilearn.github.io/dev/auto_examples/05_glm_second_level/plot_second_level_two_sample_test.html
    n_subjects = len(vps)

    condition_effect = np.hstack(([1] * n_subjects, [0] * n_subjects))
    subject_effect = np.vstack((np.eye(n_subjects), np.eye(n_subjects)))
    subjects = [f"S{i:02d}" for i in range(1, n_subjects + 1)]

    paired_design_matrix = pd.DataFrame(
        np.hstack((condition_effect[:, np.newaxis], subject_effect)),
        columns=["Ses01_Ses02", *subjects],
    )

    if plot:
        fig, ax = plt.subplots(1, 1, figsize=(8, 6), constrained_layout=True)
        plot_design_matrix(paired_design_matrix, rescale=False, axes=ax)
        ax.set_title("Paired design", fontsize=12)
        show()

    return paired_design_matrix

#-----------------------


def _clean(v):
    v = np.asarray(v, dtype=float)
    return v[np.isfinite(v)]

#-----------------------


def second_level_GLM(vol_idx, AP, volume_main):

    SES01 = os.path.join(volume_main, "ses-01", f"ses-01_{vol_idx}_{AP}_MD2MNI6mm.nii")
    SES02 = os.path.join(volume_main, "ses-02", f"ses-02_{vol_idx}_{AP}_MD2MNI6mm.nii")

    # ses-01 subjects first, then ses-02 subjects -> same order as the design matrix
    img = list(iter_img(concat_imgs([SES01, SES02])))
    second_level_model_paired = SecondLevelModel(mask_img=TEMPLATE_MASK, n_jobs=1, verbose=0).fit(img, design_matrix=matrix)  # n_jobs=1: parallelism is outside
    stat_maps_paired = second_level_model_paired.compute_contrast("Ses01_Ses02", output_type="all")
    z_score = stat_maps_paired["z_score"]

    thresholded_map1, threshold1 = threshold_stats_img(z_score, alpha=0.001, cluster_threshold=10, two_sided=True)

    z, thr = z_score.get_fdata(), thresholded_map1.get_fdata()
    row = {}
    for reg, path in (("ANT", TEMPLATE_MASK_ant), ("POST", TEMPLATE_MASK_post)):
        m = nib.load(path).get_fdata() > 0
        sig = m & (thr != 0)                       # significant voxels in this region
        zs = _clean(z[sig])
        row[f"{reg}_n_sig"] = int(sig.sum())
        row[f"{reg}_z_sig_mean"] = zs.mean() if zs.size else np.nan
        row[f"{reg}_z_sig_median"] = np.median(zs) if zs.size else np.nan
    return row

#-----------------------

matrix = GLM_matrix(vps=vps, plot=False)        # design matrix only depends on n subjects -> built once


def _MAIN_(vol_idx):   # one job = one volume cutoff
    row = {"volumes_removed": vol_idx}
    masks = {"ANT": nib.load(TEMPLATE_MASK_ant).get_fdata() > 0, "POST": nib.load(TEMPLATE_MASK_post).get_fdata() > 0}

    with tempfile.TemporaryDirectory(dir=TMP_ROOT) as volume_main:  # one temporary folder per volume cutoff

        for session in sessions:
            session_4D = []
            session_tmp = os.path.join(volume_main, session)  # one MD map per subject
            os.makedirs(session_tmp, exist_ok=True)

            for vp in vps:
                pid = f"sub-{vp:02d}"
                subjid = f"{pid}_{session}"

                derivatives = os.path.join(PRJ_path, "derivatives", pid, session, "dwi")
                anat = os.path.join(PRJ_path, "derivatives", pid, "ses-02", "anat")   # T1w from ses-02 for both sessions

                with tempfile.TemporaryDirectory(dir=session_tmp) as tmp:  # one temporary folder per subject

                    DWIs_in = os.path.join(derivatives, "Gradient_Analysis", "ABC_MD-changes", f"{subjid}_eddy-current_signal-drift_ABC_corr_T1w_b1000.nii.gz")
                    bvecs = DWIs_in.replace(".nii.gz", ".bvec")   # adjust if your gradient files are named differently
                    bvals = DWIs_in.replace(".nii.gz", ".bval")
                    # dMRI is already in T1w space -> use the T1w brain mask
                    #MASK = os.path.join(anat, "brain-extraction", f"{pid}_ses-02_desc-brain_mask.nii.gz")
                    MASK = os.path.join(anat, "resample-2mm", f"{pid}_ses-02_desc-brain_mask_t1w_2mm.nii")
                    MD2MNI6mm = os.path.join(session_tmp, f"{subjid}_{vol_idx}_{AP}_MD2MNI6mm.nii")

                   # if not os.path.exists(DWIs_in) or not os.path.exists(bvecs) or not (bvals): 
                    DWIs_in_orig = os.path.join(derivatives, "Gradient_Analysis", "ABC_MD-changes", f"{subjid}_eddy-current_signal-drift_ABC_corr_T1w.nii.gz")
                    bvecs_orig = DWIs_in_orig.replace(".nii.gz", ".bvec")   # adjust if your gradient files are named differently
                    bvals_orig = DWIs_in_orig.replace(".nii.gz", ".bval")
                    
                    subprocess.run(f"dwiextract {DWIs_in_orig} -shells 0,1000 {DWIs_in} -fslgrad {bvecs_orig} {bvals_orig} -export_grad_fsl {bvecs} {bvals} -force -nthreads {NTHR}", shell=True, check=True)

                    subprocess.run(f"mrinfo {DWIs_in}", shell=True, check=True)
                    # T1w -> MNI
                    t1w2MNI = os.path.join(anat, "mni-registration", f"{pid}_ses-02_desc-nonlin1warp_xfm.nii.gz")
                    t1w2MNI_lin = os.path.join(anat, "mni-registration", f"{pid}_ses-02_desc-nonlin0genericaffine_xfm.mat")

                    """ 
                    DWIs_in_b1000 = os.path.join(derivatives, "Gradient_Analysis", "ABC_MD-changes", f"{subjid}_eddy-current_signal-drift_ABC_corr_T1w_b1000.nii.gz")
                    bvecs_b1000 = DWIs_in.replace(".nii.gz", ".bvec")   # adjust if your gradient files are named differently
                    bvals_b1000 = DWIs_in.replace(".nii.gz", ".bval")

                    #Extract b1000
                    subprocess.run(f"dwiextract {DWIs_in} -shells 0,1000 {DWIs_Shortened} -fslgrad {bvecs} {bvals} -export_grad_fsl {bvecs_Shortened} {bvals_Shortened} -force", shell=True, check=True)
                    """ 

                    REMOVE_volumes_PlutDTIFIT_and_COREG_SMOOTH(DWIs_in, bvecs, bvals, tmp, session_tmp, subjid, vol_idx, AP, t1w2MNI, t1w2MNI_lin, MASK, vol_tot=N_volume)

                session_4D.append(MD2MNI6mm)

            # 4D nifti (subjects along the 4th dimension)
            MD2MNI6mm_vps = os.path.join(session_tmp, f"{session}_{vol_idx}_{AP}_MD2MNI6mm.nii")
            md_4D = concat_imgs(session_4D)
            md_4D.to_filename(MD2MNI6mm_vps)

            # MD stats: 1 value per session x region x cutoff (all voxels of all subjects pooled)
            md = md_4D.get_fdata(dtype=np.float32)          # (x, y, z, n_subjects)
            for reg, m in masks.items():
                v = _clean(md[m])                            # flatten voxels x subjects
                row[f"MD_{session}_{reg}_mean"] = v.mean()
                row[f"MD_{session}_{reg}_median"] = np.median(v)
                row[f"MD_{session}_{reg}_var"] = v.var(ddof=1)
            del md

            subprocess.run(f"rm -rf {session_tmp}/sub-*", shell=True, check=True)  # remove per-subject maps, keep the 4D

        # both sessions exist for this cutoff -> GLM
        row.update(second_level_GLM(vol_idx, AP, volume_main))
    return row

DWI_to_Check = r"/home/malberti/Unix_Folders/SWEEP2/derivatives/sub-43/ses-02/dwi/Gradient_Analysis/ABC_MD-changes/sub-43_ses-02_eddy-current_signal-drift_ABC_corr_T1w.nii.gz"

while not os.path.exists(DWI_to_Check):
    print(f"sub-43_ses-02, doesn't exits")
    time.sleep(100)

# 2) file appeared: wait 5 min, then start
time.sleep(0)

# 3) run once
rows = Parallel(n_jobs=1)(delayed(_MAIN_)(vol_idx) for vol_idx in range(N_volume - 6))

results = pd.DataFrame(rows).sort_values("volumes_removed")
results.to_csv(results_csv, index=False)

