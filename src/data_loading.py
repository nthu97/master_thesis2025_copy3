# data_loading.py
import mne
from config import DATA_DIR, SUBJECTS, SESSIONS, FILTER_PARAMS
from utils import load_mne, update_events, merge_dicts

def load_single_session(subject_idx, session_idx):
    """Load and preprocess data for a single session."""
    epochs, _, _, events = load_mne(DATA_DIR, subject_idx, session_idx)
    epochs.set_montage(mne.channels.make_standard_montage("biosemi128"))
    epochs.events = update_events(events, MODE_DICT)
    epochs.event_id = merge_dicts(TASK_DICT, MODE_DICT)
    
    if FILTER_PARAMS['do_filter']:
        epochs.filter(FILTER_PARAMS['f_lb'], 
                     FILTER_PARAMS['f_ub'], 
                     fir_design=FILTER_PARAMS['fir_design'])
    
    return epochs, events

def load_all_sessions():
    """Load data for all subjects and sessions."""
    eegs = {(sub, ses): [] for sub, ses in product(SUBJECTS, SESSIONS)}
    for sub, ses in product(SUBJECTS, SESSIONS):
        epochs, events = load_single_session(sub, ses)
        eegs[(sub, ses)].append(epochs)
    return eegs