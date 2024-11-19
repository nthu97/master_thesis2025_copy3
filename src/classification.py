# clasification.py
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from mne.decoding import CSP, LinearModel, Scaler, Vectorizer, cross_val_multiscore
from data_loading import load_single_session
from utils import update_events, merge_dicts

# load epoched EEG for single subject/session
subject_idx, session_idx = 1, 1
epochs, events = load_single_session(subject_idx, session_idx)
epochs.set_montage(mne.channels.make_standard_montage("biosemi128"))
epochs.events = update_events(events, vdct)
epochs.event_id = merge_dicts(TASK_DICT, MODE_DICT)

# see https://mne.tools/dev/auto_tutorials/machine-learning/50_decoding.html

# select labels of interest
cl_labels = ['Arriba/Imagined', 'Abajo/Imagined', 'Derecha/Imagined', 'Izquierda/Imagined']

# get trials
X = epochs[cl_labels].get_data() # EEG signals: n_epochs, n_meg_channels, n_times
y = epochs[cl_labels].events[:,2]  # classes

# Uses all EEG sensors and time points as separate classification
# features, so the resulting filters used are spatio-temporal
clf = make_pipeline(
    Scaler(epochs.info),
    Vectorizer(),
    LogisticRegression(solver="liblinear"),  # liblinear is faster than lbfgs
)

scores_lgr = cross_val_multiscore(clf, X, y, cv=5, n_jobs=None)

# Mean scores across cross-validation splits
score_lgr = np.mean(scores_lgr, axis=0)
print(f"Spatio-temporal: {100 * score_lgr:0.1f}%")

csp = CSP(n_components=3, norm_trace=False)
clf_csp = make_pipeline(csp, LinearModel(LogisticRegression(solver="liblinear")))
scores_csp = cross_val_multiscore(clf_csp, X, y, cv=5, n_jobs=None)
print(f"CSP: {100 * scores_csp.mean():0.1f}%")



