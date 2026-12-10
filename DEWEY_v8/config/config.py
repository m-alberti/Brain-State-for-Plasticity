# dewey/config.py
# =====================================
# ==  SET UP 
# =====================================
import getpass
user=(getpass.getuser())

DEWEY_Version="DEWEY_v8"
### set path for fsl and freesurfer
fsl_path=r"/usr/local/fsl"

fbet=0.48
gbet=0
phase_avail=1 # If phase image is available, please set it to 1 and the script will run denoising on complex data instead Mag. file only
phase_range=4096 # Phase is rescaled to radians as phase * pi / phase_range, so the input range is [-phase_range..phase_range]
# ── Standard-space references ─────────────────────────────────────────────────
MNI            = f"{fsl_path}/data/standard/MNI152_T1_2mm.nii.gz"
MNI_BRAIN      = f"{fsl_path}/data/standard/MNI152_T1_2mm_brain.nii.gz"
MNI_MASK       = f"{fsl_path}/data/standard/MNI152_T1_2mm_brain_mask.nii.gz"

## SET WORKING DIRECTORY
prj_path=f"/home/{user}/Unix_Folders/SWEEP2" # main BIDS path /home/malberti/Unix_Folders/Sweep/Pilot/SW005  ## Calathealnx/browallnx --> /home/malberti/Unix_Folders/SWEEP2/Script
project="sub-" #Common name for folders and files, for example all my sweep files are named as "sw001_ss1_dwi_AP.nii || sw001_ss1_T1w.nii"
script=f"/home/{user}/Unix_Folders/SWEEP2/Script"
config_files=f"{script}/{DEWEY_Version}/config"

HCPEX_BRAIN    = f"{script}/{DEWEY_Version}/Atlases/MNI_icbm_152_Template/tpl-MNI152NLin2009cAsym_res-02_desc-brain_T1w.nii.gz"
HCPEX_MASK     = f"{script}/{DEWEY_Version}/Atlases/MNI_icbm_152_Template/tpl-MNI152NLin2009cAsym_res-02_desc-brain_mask.nii.gz"

vps = [0]#, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43] #, 36, 37, 38, 39, 40, 41, 42, 43]
sessions=["ses-01" ,"ses-02"] #same with potatoes THE SCRIPT ASSUMES THAT SESSIONS FOLDER ARE NAMED AS 'ses-0*'  #Number 1, sess1 checl 
APs=["A","B","C"] 

TMP_ROOT=r"/mnt/DATA/malberti/" #temporary folder for intermediate files - to avoid memory issues (AKA complitely fill KFS in case of mistakes, all temporary files are created and live  here)

#Require further set-up
#Each step has its own parallelization, as well are the numbre of threas setted on mrtrix3 * command line, 
TOT_nthreads=18 #number of threads for parallel processing, this is the maximum number of threads that will be used by mrtrix3 commands.

# Number of parallel processes (subject-sessions processed at the same time) for each step
N_PAR_POOL = {
    "preparation": 2,
    "denoising": 1,
    "gibbs_ring" : 1,
    "topup" : 1,
    "eddy"  : 1,
    "signal_drift" : 1,
    "tensor_fit" : 1,
    "kurtosis_fit" : 1,
    "noddi_fit" : 1,
    "coregistration" : 1,
    "smoothing":1
}
