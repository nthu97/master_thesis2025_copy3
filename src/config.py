import os
import sys
import numpy as np

# Paths
CODE_DIR = r'C:\Users\bartek\GitHub\master_thesis'
DATA_DIR = r'C:\Users\bartek\GitHub\magisterka\intention_decoding\KU Leuven\Liuyin Yang - intention_decoding\tutorial_Nieto_et_al_2022\eeg-imagined-speech-nieto'

# Add code directory to python path
sys.path.append(CODE_DIR)

# Subjects and sessions
SUBJECTS = np.arange(1, 11)
SESSIONS = np.arange(1, 4)

# Tasks and modes
TASK_DICT = {'Arriba': 0, 'Abajo': 1, 'Derecha': 2, 'Izquierda': 3}
MODE_DICT = {'Spoken': 0, 'Imagined': 1, 'Visual': 2}

# Frequency bands
BANDS = {
    'Delta (0-4 Hz)': (0, 4),
    'Theta (4-8 Hz)': (4, 8),
    'Alpha (8-12 Hz)': (8, 12),
    'Beta (12-30 Hz)': (12, 30),
    'Gamma (30-45 Hz)': (30, 45)
}

# Filter parameters
FILTER_PARAMS = {
    'do_filter': True,
    'f_lb': None,
    'f_ub': 64,
    'fir_design': 'firwin'
}