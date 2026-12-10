"""
SET UP lib. and main flags
---------------------------------------------
DEBUGGING / LOGGING FLAGS
"""
import subprocess
import os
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
import time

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

METRICS = {
    "Tensor":   ["FA", "MD"],
  #  "Kurtosis": ["MK", "kMD", "kFA"],
  #  "NODDI":    ["NDI", "ODI", "FWF"],
} 

# Select oder of AP and PAs - Relatative to SWEEP2
APs=["ABC"]

vps = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 39, 40, 41, 43, 18, 19, 20, 21, 23, 24, 22, 25, 26, 27, 28, 29, 30, 31, 33, 34, 35, 36, 37, 38, 42, 0, 1, 2] #[i for i in range(0,2) if i not in [32]] 
sessions = ["ses-01", "ses-02"]    # THE SCRIPT ASSUMES THAT SESSIONS FOLDER ARE NAMED AS 'ses-0*'

# Direction SET
vp_ABC=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 39, 40, 41, 43]
vp_BCA=[18, 19, 20, 21, 23, 24, 22, 25, 26, 27, 28, 29, 30, 31, 33, 34, 35, 36, 37, 38, 42]

vps = vp_BCA

TEMPLATE = r"/usr/local/fsl/data/standard/MNI152_T1_2mm_brain.nii.gz"
TEMPLATE_MASK = r"/usr/local/fsl/data/standard/MNI152_T1_2mm_brain_mask.nii.gz"
TEMPLATE_MASK_ant=r"/home/malberti/Unix_Folders/SWEEP2/MNI152_T1_2mm_brain_mask_ant_alt.nii.gz" 
TEMPLATE_MASK_post=r"/home/malberti/Unix_Folders/SWEEP2/MNI152_T1_2mm_brain_mask_post_alt.nii.gz"

KERNEL = []
SMOOTHING = "6mm"
l2fwhm = [1.69865806, 2.54798709]   # KERNEL 4 mni space smoothing in mm l2fwhm=(4 6)

SHELLs = [0, 500, 1000, 1500, 2000, 2800]
PRJ_path = r"/home/malberti/Unix_Folders/SWEEP2"
TMP_ROOT = r"/data_hdd/malberti/SWEEP2" #"/mnt/DATA/malberti"#
NP_JOB = 10
N_volume = 121
SLIDING_W_size = 6                              # number of b1000 volumes in each window
# Consider the b1000 only:
AP = "ABC"
results_csv = os.path.join(TMP_ROOT, f"zscore_vs_removed_volumes_ABC_b1000_SW-6_alt_BCA.csv")
NTHR = 24

def REMOVE_volumes_PlutDTIFIT_and_COREG_SMOOTH(DWIs_in, bvecs, bvals,
                                                tmp, session_tmp,
                                                subjid, vol_idx, VOLUMEs_END, AP,
                                                t1w2MNI, t1w2MNI_lin, MASK, vol_tot,
                                                b_target=1000, b_tol=50):

    DWIs_b1000 = os.path.join(tmp, f"{subjid}_{vol_idx}-{VOLUMEs_END}_{AP}_b1000.mif")      # separate output: never overwrite the input
    bvecs_b1000 = os.path.join(tmp, f"{subjid}_{vol_idx}-{VOLUMEs_END}_{AP}_b1000.bvec")
    bvals_b1000 = os.path.join(tmp, f"{subjid}_{vol_idx}-{VOLUMEs_END}_{AP}_b1000.bval")

    DWIs_b0 = os.path.join(tmp, f"{subjid}_{vol_idx}-{VOLUMEs_END}_{AP}_b0.mif")
    bvecs_b0 = os.path.join(tmp, f"{subjid}_{vol_idx}-{VOLUMEs_END}_{AP}_b0.bvec")
    bvals_b0 = os.path.join(tmp, f"{subjid}_{vol_idx}-{VOLUMEs_END}_{AP}_b0.bval")

    DWIs_Cut = os.path.join(tmp, f"{subjid}_{vol_idx}-{VOLUMEs_END}_{AP}_cut.mif")
    bvecs_Cut = os.path.join(tmp, f"{subjid}_{vol_idx}-{VOLUMEs_END}_{AP}_cut.bvec")
    bvals_Cut = os.path.join(tmp, f"{subjid}_{vol_idx}-{VOLUMEs_END}_{AP}_cut.bval")

    # b0 + window: own names (before they had the same name as the *_cut files and overwrote them)
    DWIs_Cut_plus_Bzero = os.path.join(tmp, f"{subjid}_{vol_idx}-{VOLUMEs_END}_{AP}_cut_b0.mif")
    DWIs_nii            = os.path.join(tmp, f"{subjid}_{vol_idx}-{VOLUMEs_END}_{AP}_cut_b0.nii.gz")
    bvecs_Cut_plus_Bzero = os.path.join(tmp, f"{subjid}_{vol_idx}-{VOLUMEs_END}_{AP}_cut_b0.bvec")
    bvals_Cut_plus_Bzero = os.path.join(tmp, f"{subjid}_{vol_idx}-{VOLUMEs_END}_{AP}_cut_b0.bval")

    dti_out = os.path.join(tmp, f"{subjid}_{vol_idx}-{VOLUMEs_END}_{AP}")
    MD = os.path.join(tmp, f"{subjid}_{vol_idx}-{VOLUMEs_END}_{AP}_MD.nii")             # dtifit writes <base>_MD.nii (FSLOUTPUTTYPE=NIFTI)
    MD2MNI = os.path.join(tmp, f"{subjid}_{vol_idx}-{VOLUMEs_END}_{AP}_MD2MNI.nii")
    MD2MNI6mm = os.path.join(session_tmp, f"{subjid}_{vol_idx}-{VOLUMEs_END}_{AP}_MD2MNI6mm.nii")
    # This time, select a sliding window of N bvecs and move it across following bvals 
    #if not os.path.exists(DWIs_b1000) or not os.path.exists(DWIs_b0):
        # 1) extract b=1000 
    subprocess.run(f"dwiextract {DWIs_in} -shell 1000 {DWIs_b1000} -fslgrad {bvecs} {bvals} -export_grad_fsl {bvecs_b1000} {bvals_b1000} -force -nthreads {NTHR}", shell=True, check=True)
        # 2) extract b0 
    subprocess.run(f"dwiextract {DWIs_in} -bzero {DWIs_b0} -fslgrad {bvecs} {bvals} -export_grad_fsl {bvecs_b0} {bvals_b0} -force -nthreads {NTHR}", shell=True, check=True)

    # Now, select the volumes: -coord is inclusive, VOLUMEs_END is exclusive -> exactly SLIDING_W_size volumes
    subprocess.run(f"mrconvert {DWIs_b1000} {DWIs_Cut} -fslgrad {bvecs_b1000} {bvals_b1000} -export_grad_fsl {bvecs_Cut} {bvals_Cut} -coord 3 {vol_idx}:{VOLUMEs_END} -force -nthreads {NTHR}", shell=True, check=True)
    # subprocess.run(f"mrinfo {DWIs_Cut}", shell=True, check=True)
    
    # Concat bzero and b1000
    subprocess.run(f"mrcat -axis 3 {DWIs_b0} {DWIs_Cut} {DWIs_Cut_plus_Bzero} -force -nthreads {NTHR}", shell=True, check=True)
    subprocess.run(f"mrconvert {DWIs_Cut_plus_Bzero} {DWIs_nii} -export_grad_fsl {bvecs_Cut_plus_Bzero} {bvals_Cut_plus_Bzero} -force -nthreads {NTHR}", shell=True, check=True)
    
    """ 
#    # ── sanity checks before dtifit ──────────────────────────────
#    data = nib.load(DWIs_nii).get_fdata(dtype=np.float32)
#    mask = nib.load(MASK).get_fdata() > 0
#    bv = np.loadtxt(bvecs_Cut_plus_Bzero)          # (3, N)
#    bl = np.loadtxt(bvals_Cut_plus_Bzero)          # (N,)
#    g = bv[:, bl > b_tol].T                        # DW directions only
#   norms = np.linalg.norm(g, axis=1)

#    problems = [] #claude added it
#    if not (data.shape[3] == bl.size == bv.shape[1]):
#        problems.append(f"counts differ: vol={data.shape[3]}, bval={bl.size}, bvec={bv.shape[1]}")
#    if mask.shape != data.shape[:3]:
#        problems.append(f"mask shape {mask.shape} != data shape {data.shape[:3]}")
#    elif not np.isfinite(data[mask]).all():
#        bad_vols = np.where(~np.isfinite(data[mask]).all(axis=0))[0]
#        problems.append(f"NaN/Inf inside the mask in volumes {bad_vols.tolist()}")
#    if np.any(norms < 0.5):
#        problems.append(f"zero/invalid bvec in DW volumes {np.where(norms < 0.5)[0].tolist()}")
#    else:
#        gn = g / norms[:, None]
#        B = np.column_stack((gn[:, 0]**2, gn[:, 1]**2, gn[:, 2]**2, 2*gn[:, 0]*gn[:, 1], 2*gn[:, 0]*gn[:, 2], 2*gn[:, 1]*gn[:, 2]))
#        rank, cond = np.linalg.matrix_rank(B), np.linalg.cond(B)
#        print(f"{subjid} window {vol_idx}-{VOLUMEs_END}: b0={int((bl <= b_tol).sum())}, DW={len(g)}, rank={rank}, cond={cond:.1f}")
#        if rank < 6:
#            problems.append(f"tensor design is rank-deficient (rank {rank} < 6)")
#    del data

#    if problems:
#        dbg = os.path.join(TMP_ROOT, "dtifit_debug", f"{subjid}_{vol_idx}")      # persistent copy: tmp is deleted on exit
#        os.makedirs(dbg, exist_ok=True)
#        subprocess.run(f"cp {DWIs_nii} {bvecs_Cut_plus_Bzero} {bvals_Cut_plus_Bzero} {dbg}", shell=True)
#        raise ValueError(f"{subjid} window {vol_idx}-{VOLUMEs_END}: " + " | ".join(problems) + f" (files copied to {dbg})")

    """
    subprocess.run(f"dtifit -k {DWIs_nii} -o {dti_out} -m {MASK} -r {bvecs_Cut_plus_Bzero} -b {bvals_Cut_plus_Bzero}", shell=True, check=True)

    # coreg MD (ANTs applies transforms last-to-first: warp listed first, affine second)
    subprocess.run(f"antsApplyTransforms -d 3 -e 0 -i {MD} -r {TEMPLATE} -o {MD2MNI} -n Linear --transform {t1w2MNI} --transform {t1w2MNI_lin} --verbose 0", shell=True, check=True)

    # smooth MD (normalised smoothing inside the mask)
    tmp1 = os.path.join(tmp, "tt1.nii")
    tmp2 = os.path.join(tmp, "tt2.nii")

    subprocess.run(f"fslmaths {MD2MNI} -mas {TEMPLATE_MASK} -s {l2fwhm[1]} -mas {TEMPLATE_MASK} {tmp1}", shell=True, check=True)
    subprocess.run(f"fslmaths {TEMPLATE_MASK} -s {l2fwhm[1]} -mas {TEMPLATE_MASK} {tmp2}", shell=True, check=True)
    subprocess.run(f"fslmaths {tmp1} -div {tmp2} {MD2MNI6mm}", shell=True, check=True)

    if subjid == "sub-04_ses-01" and vol_idx > 200000: 
        subprocess.run(f"fsleyes {DWIs_nii}", shell=True, check=True)

    print(f"Completed: {MD2MNI6mm} | Volumes removed: {vol_idx}-{VOLUMEs_END}|{vol_tot}")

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

GLASS_DIR = r"/home/malberti/Unix_Folders/FF_DWI_DRIFT_Analysis/glass_brains"
os.makedirs(GLASS_DIR, exist_ok=True)

def second_level_GLM(vol_idx, VOLUMEs_END, AP, volume_main):

    i = 0 

    SES01 = os.path.join(volume_main, "ses-01", f"ses-01_{vol_idx}-{VOLUMEs_END}_{AP}_MD2MNI6mm.nii")
    SES02 = os.path.join(volume_main, "ses-02", f"ses-02_{vol_idx}-{VOLUMEs_END}_{AP}_MD2MNI6mm.nii")

    # ses-01 subjects first, then ses-02 subjects -> same order as the design matrix
    img = list(iter_img(concat_imgs([SES01, SES02])))
    second_level_model_paired = SecondLevelModel(mask_img=TEMPLATE_MASK, n_jobs=1, verbose=0).fit(img, design_matrix=matrix)  # n_jobs=1: parallelism is outside
    stat_maps_paired = second_level_model_paired.compute_contrast("Ses01_Ses02", output_type="all")
    z_score = stat_maps_paired["z_score"]

    thresholded_map1, threshold1 = threshold_stats_img(z_score, alpha=0.001, height_control='fpr', cluster_threshold=10, two_sided=True)
    if i==0:
        # glass brain of the thresholded z map, one png per window (saved outside the temp folder)
        plotting.plot_glass_brain(thresholded_map1, colorbar=True, plot_abs=False, symmetric_cbar=True,
                                title=f"Ses01 vs Ses02 z-map | b1000 vols {vol_idx}-{VOLUMEs_END} | |z|>{threshold1:.2f}",
                                output_file=os.path.join(GLASS_DIR, f"glassbrain_z_{vol_idx}-{VOLUMEs_END}_{AP}.png"))
    else: 
        if i == 5: 
            i = 0
    
    i += 1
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

matrix = GLM_matrix(vps, plot=False)        # design matrix only depends on n subjects -> built once


def _MAIN_(vol_idx):   # one job = one sliding window
    row = {"volumes_removed": vol_idx}
    masks = {"ANT": nib.load(TEMPLATE_MASK_ant).get_fdata() > 0, "POST": nib.load(TEMPLATE_MASK_post).get_fdata() > 0}
    VOLUMEs_END = (vol_idx) + SLIDING_W_size          # window = b1000 volumes vol_idx ... VOLUMEs_END-1

    with tempfile.TemporaryDirectory(dir=TMP_ROOT) as volume_main:  # one temporary folder per window

        for session in sessions:
            session_4D = []
            session_tmp = os.path.join(volume_main, session)  # one MD map per subject
            os.makedirs(session_tmp, exist_ok=True)
            
           # session_tmp = f"TMP_ROOT"
            
            for vp in vps:
                pid = f"sub-{vp:02d}"
                subjid = f"{pid}_{session}"

                derivatives = os.path.join(PRJ_path, "derivatives", pid, session, "dwi")
                anat = os.path.join(PRJ_path, "derivatives", pid, "ses-02", "anat")   # T1w from ses-02 for both sessions

                with tempfile.TemporaryDirectory(dir=volume_main) as tmp:  # one temporary folder per subject
                   # tmp = os.path.join(session_tmp, f"{subjid}")
                    # os.makedirs(tmp, exist_ok=True)
                    DWIs_in = os.path.join(derivatives, "Gradient_Analysis", "ABC_MD-changes", f"{subjid}_eddy-current_signal-drift_ABC_corr_T1w.nii.gz")
                    bvecs = DWIs_in.replace(".nii.gz", ".bvec")   # adjust if your gradient files are named differently
                    bvals = DWIs_in.replace(".nii.gz", ".bval")
                    # dMRI is already in T1w space -> use the T1w brain mask
                    MASK = os.path.join(anat, "resample-2mm", f"{pid}_ses-02_desc-brain_mask_t1w_2mm.nii")
                    MD2MNI6mm = os.path.join(session_tmp, f"{subjid}_{vol_idx}-{VOLUMEs_END}_{AP}_MD2MNI6mm.nii")

                    if not os.path.exists(DWIs_in): 
                        print(f"Extracting - {DWIs_in}")
                        subprocess.run(f"dwiextract {os.path.join(derivatives, "Gradient_Analysis", "ABC_MD-changes", f"{subjid}_eddy-current_signal-drift_ABC_corr_T1w.nii.gz")} -shells 0,1000 {DWIs_in}" 
                                       f" -fslgrad {os.path.join(derivatives, "Gradient_Analysis", "ABC_MD-changes", f"{subjid}_eddy-current_signal-drift_ABC_corr_T1w.bvec")} {os.path.join(derivatives, "Gradient_Analysis", "ABC_MD-changes", f"{subjid}_eddy-current_signal-drift_ABC_corr_T1w.bval")}  -export_grad_fsl {bvecs} {bvals} -force", shell=True, check=True)

                    #subprocess.run(f"mrinfo {DWIs_in}", shell=True, check=True)
                    # T1w -> MNI
                    t1w2MNI = os.path.join(anat, "mni-registration", f"{pid}_ses-02_desc-nonlin1warp_xfm.nii.gz")
                    t1w2MNI_lin = os.path.join(anat, "mni-registration", f"{pid}_ses-02_desc-nonlin0genericaffine_xfm.mat")

                    REMOVE_volumes_PlutDTIFIT_and_COREG_SMOOTH(DWIs_in, bvecs, bvals, tmp, session_tmp, subjid, vol_idx, VOLUMEs_END, AP, t1w2MNI, t1w2MNI_lin, MASK, vol_tot=N_b1000)
                    
                session_4D.append(MD2MNI6mm)
                
            # 4D nifti (subjects along the 4th dimension)
            MD2MNI6mm_vps = os.path.join(session_tmp, f"{session}_{vol_idx}-{VOLUMEs_END}_{AP}_MD2MNI6mm.nii")
            md_4D = concat_imgs(session_4D)
            md_4D.to_filename(MD2MNI6mm_vps)

            # MD stats: 1 value per session x region x window (all voxels of all subjects pooled)
            md = md_4D.get_fdata(dtype=np.float32)          # (x, y, z, n_subjects)
            for reg, m in masks.items():
                v = _clean(md[m])                            # flatten voxels x subjects
                row[f"MD_{session}_{reg}_mean"] = v.mean()
                row[f"MD_{session}_{reg}_median"] = np.median(v)
                row[f"MD_{session}_{reg}_var"] = v.var(ddof=1)
            del md

            #subprocess.run(f"rm -rf {session_tmp}/sub-*", shell=True, check=True)  # remove per-subject maps, keep the 4D

        # both sessions exist for this window -> GLM
        row.update(second_level_GLM(vol_idx, VOLUMEs_END, AP, volume_main))
    return row

DWI_to_Check = r"/home/malberti/Unix_Folders/SWEEP2/derivatives/sub-43/ses-02/dwi/Gradient_Analysis/ABC_MD-changes/sub-43_ses-02_eddy-current_signal-drift_ABC_corr_T1w.nii.gz"

while not os.path.exists(DWI_to_Check):
    print(f"sub-43_ses-02, doesn't exits")
    time.sleep(100)

# 2) file appeared: wait 5 min, then start
time.sleep(0)

# number of b1000 volumes (the window slides over these only)
bvals_ref = np.loadtxt(os.path.join(PRJ_path, "derivatives", f"sub-{vps[0]:02d}", sessions[0], "dwi", "Gradient_Analysis", "ABC_MD-changes",
                                    f"sub-{vps[0]:02d}_{sessions[0]}_eddy-current_signal-drift_ABC_corr_T1w_b1000.bval")).flatten()

N_b1000 = int((np.abs(bvals_ref - 1000) <= 50).sum())#Be sure that there are always at least 6 volumes
print(f"b1000 volumes: {N_b1000} -> {N_b1000 - SLIDING_W_size + 2} windows of {SLIDING_W_size}")

# 3) run once
rows = Parallel(n_jobs=5)(delayed(_MAIN_)(vol_idx) for vol_idx in range(N_b1000 - (SLIDING_W_size + 2)))  # one job = one sliding window

results = pd.DataFrame(rows).sort_values("volumes_removed")
results.to_csv(results_csv, index=False)
