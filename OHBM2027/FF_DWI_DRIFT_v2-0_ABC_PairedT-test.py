#================================
# CONFIGURE
#================================


import os
import re
import glob
import tempfile
import subprocess
import warnings

import numpy as np
import pandas as pd
import nibabel as nib
import seaborn as sns
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from joblib import Parallel, delayed
from nibabel.affines import apply_affine
from scipy.interpolate import RBFInterpolator
from scipy.spatial.distance import pdist

from nilearn import image as nimg
from nilearn.glm import threshold_stats_img
from nilearn.glm.second_level import SecondLevelModel
from nilearn.plotting import plot_design_matrix, plot_glass_brain, plot_roi, show


vps = [i for i in range(37,44) if i not in [32]] 
sessions = ["ses-01", "ses-02"]
APs = ["A","B", "C"]

# Direction SET
vp_ABC=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 39, 40, 41, 43]
vp_BCA=[18, 19, 20, 21, 23, 24, 22, 25, 26, 27, 28, 29, 30, 31, 33, 34, 35, 36, 37, 38, 42]

TEMPLATE = r"/usr/local/fsl/data/standard/MNI152_T1_2mm_brain.nii.gz"
TEMPLATE_MASK = r"/usr/local/fsl/data/standard/MNI152_T1_2mm_brain_mask.nii.gz"
ROOT_HDD = r"/data_hdd/malberti/SWEEP2"
KERNEL = []
SMOOTHING = "6mm"
l2fwhm = [1.69865806, 2.54798709]   # KERNEL 4 mni space smoothing in mm l2fwhm=(4 6)

SHELLs = [0, 500, 1000, 1500, 2000, 2800]

PRJ_path = r"/home/malberti/Unix_Folders/SWEEP2"

import os, glob, shutil, subprocess
from joblib import Parallel, delayed

def COMPUTE_MD_from_ABC(vp, session):
    pid = f"sub-{vp:02d}"
    subjid = f"{pid}_{session}"
    derivatives = os.path.join(PRJ_path, "derivatives", pid, session, "dwi")
    gradient_analysis = os.path.join(derivatives, "Gradient_Analysis")
    coreg = os.path.join(derivatives, "coreg")  # dwi --> T1w matrix
    Reorder_out_dir = os.path.join(gradient_analysis, "ABC_MD-changes")
    os.makedirs(Reorder_out_dir, exist_ok=True)

    anat = os.path.join(PRJ_path, "derivatives", pid, "ses-02", "anat")
    t1w = os.path.join(anat, "resample-2mm", f"{pid}_ses-02_desc-brain_t1w_2mm.nii") #_desc-brain_mask_t1w_2mm.nii  sub-00_ses-02_desc-brain_t1w_2mm.nii 
    t1w_mask = os.path.join(anat, "resample-2mm", f"{pid}_ses-02_desc-brain_mask_t1w_2mm.nii")
    t1w2MNI = os.path.join(anat, "mni-registration", f"{pid}_ses-02_desc-nonlin1warp_xfm.nii.gz")  #Non sub-200_ses-02_desc-nonlin1warp_xfm linear warp 
    t1w2MNI_lin = os.path.join(anat, "mni-registration", f"{pid}_ses-02_desc-nonlin0genericaffine_xfm.mat")
        
    for AP in APs:
        DWIs = os.path.join(derivatives, "signal_drift", f"{subjid}_eddy-current_signal-drift_{AP}_corr.nii.gz")
        DWIs_T1w = os.path.join(Reorder_out_dir, f"{subjid}_eddy-current_signal-drift_{AP}_corr_T1w.nii.gz")
        DWIs_T1w_mif = os.path.join(Reorder_out_dir, f"{subjid}_eddy-current_signal-drift_{AP}_corr_T1w.mif")
        BVECs = os.path.join(derivatives, "signal_drift", f"{subjid}_dwi_eddy_corrected_{AP}_noPA.eddy_rotated_bvecs")
        BVALs = os.path.join(derivatives, "signal_drift", f"{subjid}_dwi_eddy_corrected_{AP}_noPA.bval")
        FA2t1w_matrix = os.path.join(coreg, f"{subjid}_{AP}_FA2t1w_0GenericAffine.mat")

        #if not os.path.exists(os.path.join(Reorder_out_dir, f"{subjid}_eddy-current_signal-drift_{AP}_corr_T1w.mif")):
        #    if os.path.exists(DWIs_T1w): 
        #        subprocess.run(f"mrconvert {DWIs_T1w} {DWIs_T1w_mif} -fslgrad {BVECs} {BVALs} -force ", shell=True, check=True)
        #    else:
        with tempfile.TemporaryDirectory(dir=ROOT_HDD) as tmp:
            print(f"\n Subj: {pid} \n Ses: {session} \n Set: {AP} \n")

            subprocess.run(f"fslsplit {DWIs} {os.path.join(tmp, 'vol')}", shell=True, check=True)
            vol_files = sorted(glob.glob(os.path.join(tmp, "vol*")))
            N_volumes = len(vol_files)

            # Coreg dwi --> T1w space, volume by volume (output to a new file, not in place)
            for count, volume in enumerate(vol_files, start=1):
                reg = os.path.join(tmp, f"reg_{os.path.basename(volume)}")
                print(f" {subjid} {AP}: volume {count}/{N_volumes}")
                subprocess.run(f"antsApplyTransforms -d 3 -e 0 -i {volume} -r {os.path.join(anat, "resample-2mm", f"{pid}_ses-02_desc-brain_t1w_2mm.nii")} -o {reg} -n Linear --transform {FA2t1w_matrix}  --verbose 0", shell=True, check=True)
            
            reg_files = sorted(glob.glob(os.path.join(tmp,"reg_vol*")))
            T1wvolume = " ".join(reg_files)
            subprocess.run(f"mrcat {T1wvolume} {DWIs_T1w} -force", shell=True, check=True)
            subprocess.run(f"mrconvert {DWIs_T1w} {DWIs_T1w_mif} -fslgrad {BVECs} {BVALs} -force ", shell=True, check=True)

        print(f"\n Completed: {DWIs_T1w_mif}")

    with tempfile.TemporaryDirectory(dir=ROOT_HDD) as tmp:
        print(f"Merging A, B and C....")
        DWIs_T1w_ABC = os.path.join(Reorder_out_dir, f"{subjid}_eddy-current_signal-drift_ABC_corr_T1w.mif")
        DWIs_T1w_A = os.path.join(Reorder_out_dir, f"{subjid}_eddy-current_signal-drift_A_corr_T1w.mif")
        DWIs_T1w_B = os.path.join(Reorder_out_dir, f"{subjid}_eddy-current_signal-drift_B_corr_T1w.mif")
        DWIs_T1w_C = os.path.join(Reorder_out_dir, f"{subjid}_eddy-current_signal-drift_C_corr_T1w.mif")

        subprocess.run(f"mrcat {DWIs_T1w_A} {DWIs_T1w_B} {DWIs_T1w_C} {DWIs_T1w_ABC} -force", shell=True, check=True)
        subprocess.run(f"mrinfo {DWIs_T1w_ABC}", shell=True, check=True)

        # RUN DTIFIT and compute MD
        DWIs_T1w_b1000 = os.path.join(tmp, f"{subjid}_eddy-current_signal-drift_ABC_corr_T1w_b1000.nii.gz")
        BVECs_b1000 = os.path.join(tmp, f"{subjid}_eddy-current_signal-drift_ABC_corr_T1w_b1000.bvec")
        BVALs_b1000 = os.path.join(tmp, f"{subjid}_eddy-current_signal-drift_ABC_corr_T1w_b1000.bval")

        DTIFIT_outpath = os.path.join(Reorder_out_dir, "dtifit")
        os.makedirs(DTIFIT_outpath, exist_ok=True)
        DTIFIT_out = os.path.join(DTIFIT_outpath, f"{subjid}_eddy-current_signal-drift_ABC_corr_T1w_dtifit")

        subprocess.run(f"dwiextract {DWIs_T1w_ABC} {DWIs_T1w_b1000} -shells 0,1000 -export_grad_fsl {BVECs_b1000} {BVALs_b1000} -force", shell=True, check=True)
        subprocess.run(f"dtifit -k {DWIs_T1w_b1000} -o {DTIFIT_out} -m {t1w_mask} -r {BVECs_b1000} -b {BVALs_b1000} -V", shell=True, check=True)    
        subprocess.run(f"mrconvert {DWIs_T1w_ABC} {os.path.join(Reorder_out_dir, f"{subjid}_eddy-current_signal-drift_ABC_corr_T1w.nii.gz")} -export_grad_fsl {os.path.join(Reorder_out_dir, f"{subjid}_eddy-current_signal-drift_ABC_corr_T1w.bvec")} {os.path.join(Reorder_out_dir, f"{subjid}_eddy-current_signal-drift_ABC_corr_T1w.bval")} -force", shell=True, check=True)
    
        print(f"Completed: {DTIFIT_out}")
        #Remove useless files: 
        os.remove(DWIs_T1w_ABC)
        os.remove(DWIs_T1w_A)
        os.remove(DWIs_T1w_B)
        os.remove(DWIs_T1w_C)

        # coreg dtifit maps (T1w space) -> MNI space
        
        MNI_out_dir = os.path.join(DTIFIT_outpath, "MNI6mm")
        os.makedirs(MNI_out_dir, exist_ok=True)

        for metric in ("MD", "FA"):
            native = os.path.join(DTIFIT_outpath, f"{subjid}_eddy-current_signal-drift_ABC_corr_T1w_dtifit_{metric}.nii")
            in_mni = os.path.join(tmp, f"{subjid}_eddy-current_signal-drift_ABC_corr_T1w_dtifit_{metric}_MNI.nii")
            in_mni6mm = os.path.join(MNI_out_dir, f"{subjid}_eddy-current_signal-drift_ABC_corr_T1w_dtifit_{metric}_MNI6mm.nii")

            subprocess.run(f"antsApplyTransforms -d 3 -e 0 -i {native} -r {TEMPLATE} -o {in_mni} -n Linear --transform {t1w2MNI} --transform {t1w2MNI_lin}", shell=True, check=True)
            
            tmp1 = os.path.join(MNI_out_dir, "tt1.nii.gz")
            tmp2 = os.path.join(MNI_out_dir, "tt2.nii.gz")
            
            subprocess.run(f"fslmaths {in_mni} -mas {TEMPLATE_MASK} -s {l2fwhm[1]} -mas {TEMPLATE_MASK} {tmp1}", shell=True)
            subprocess.run(f"fslmaths {TEMPLATE_MASK} -s {l2fwhm[1]} -mas {TEMPLATE_MASK} {tmp2}", shell=True)
            subprocess.run(f"fslmaths {tmp1} -div {tmp2} {in_mni6mm}", shell=True)
            print(f"Completed: {in_mni6mm}")
             

Parallel(n_jobs=1)(delayed(COMPUTE_MD_from_ABC)(vp, session) for vp in vps for session in sessions)
