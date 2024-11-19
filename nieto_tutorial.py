# load packages
import os, sys
import itertools
from itertools import product
import logging
import copy
import numpy as np
import scipy.stats as stats
import mne
import matplotlib.pyplot as plt


# paths to directories
code_dir = r'C:\Users\bartek\GitHub\master_thesis' # Adapt to your setup
data_dir = r'C:\Users\bartek\GitHub\magisterka\intention_decoding\KU Leuven\Liuyin Yang - intention_decoding\tutorial_Nieto_et_al_2022\eeg-imagined-speech-nieto' # Adapt to your setup

# add code directory to python path
sys.path.append(code_dir)

# local imports
import utils
from utils import merge_dicts

# setup parameters for nicer plots
plt.style.use('default') # 'dark_background'
plt.rcParams["figure.figsize"] = (8,8)

# logging
mne.set_log_level('ERROR')
logging.basicConfig(stream=sys.stdout, level=logging.INFO, format='%(asctime)s %(message)s', datefmt='%H:%M:%S')


# subjects and sessions
subjects = np.arange(1, 11)
sessions = np.arange(1, 4)

# tasks and modes
task_dct = {'Arriba': 0, 'Abajo': 1, 'Derecha': 2, 'Izquierda': 3}
mode_dct = {'Spoken': 0, 'Imagined': 1, 'Visual': 2}
tasks = list(task_dct.keys())
modes = list(mode_dct.keys())
ntasks = len(tasks)
nmodes = len(modes)

# joint conditions (= instructions) 
kdct, vdct = merge_dicts(task_dct, mode_dct)
kdct = {'/'.join(k): v for k, v in kdct.items()}
conditions = list(kdct.keys())
print(kdct) # condition > label dictionairy 

# load epoched EEG for single subject/session
subject_idx, session_idx = 1, 1
epochs, _, _, events = utils.load_mne(data_dir, subject_idx, session_idx)
epochs.set_montage(mne.channels.make_standard_montage("biosemi128"))
epochs.events = utils.update_events(events, vdct)
epochs.event_id = kdct

# description of the loaded epochs
print(epochs)
print(events)
# [1818234       0       2       1]
# time - trail class - trails condition - trial session
# Description below
# Trial class: 0 - Arriba, 1 - Abajo, 2 - Derecha, 3 - Izquierda
# trial condition: 0 - Spoken, 1 - Imagined, 2 - Visual
# trial session: 1, 2, 3

# Inspect the dimension of the epoched data
print(f'Epoch shape: {epochs.get_data().shape} = (no. trials x no. channels x no. timepoints)')

# Show EEG sensor positions (Nieto et al. (2022))
_ = epochs.plot_sensors(show=False, show_names=True)

# biosemi montage (used in Nieto et al. 2022, same as above) 
biosemi_montage = mne.channels.make_standard_montage("biosemi128")
biosemi = biosemi_montage.get_positions()['ch_pos']
_ = biosemi_montage.plot(show=False, show_names=True)

# standard 10-20 montage (most commonly used)
standard_montage = mne.channels.make_standard_montage("standard_1020")
standard = standard_montage.get_positions()['ch_pos']
_ = standard_montage.plot(show=False)

from utils import closest_channels
ch_names = epochs.info['ch_names']

# closest channel mapping from biosemi128 to standard 10-20
std_dct, bio2std_dct = closest_channels(biosemi, standard)
print(bio2std_dct) 

# group per 10-20 channel
std2bio_dct = {ch_std: [] for ch_std in bio2std_dct.values()}
for ch_bio, ch_std in bio2std_dct.items():
    std2bio_dct[ch_std].append(ch_bio)
print(std2bio_dct) 
    
# group per 10-20 region
region_dct = {'F': 'Frontal', 'C': 'Central', 'T': 'Temporal', 'P': 'Parietal', 'O': 'Occipital', 'I': 'Inion', 'A': 'Auricular'}
std_groups = {region: [] for region in region_dct.values()}
for ch_std, ch_bio in std2bio_dct.items():
    std_groups[region_dct[ch_std[0]]].extend(mne.pick_channels(ch_names, include=ch_bio))
print(std_groups) 

# channel groups
picks_dict = {
    'ch-all': ch_names,
    'ch<5': [ch_name for ch_name in ch_names if int(ch_name[1:]) < 5],  
}

# temporal groups
temp_left_picks = [
    'D8', 'D9', 'D10', 
    'D23', 'D22', 'D21', 
    'D24', 'D25', 'D26'
    ]
temp_right_picks = [
    'B27', 'B28', 'B29', 
    'B26', 'B25', 'B24', 
    'B14', 'B15', 'B16'
    ]
picks_dict['temporal-L'] = temp_left_picks
picks_dict['temporal-R'] = temp_right_picks

# show single epoch = trial
trial_idx = 0
epochs[trial_idx].plot(events=events) 

# Power Spectral Density (PSD)
_ = epochs[trial_idx].plot_psd(show=False)


event_label = "Abajo/Imagined"
_ = epochs[event_label].plot_psd(picks=std2bio_dct['Cz'], average=True, show=False)


# Band-pass filter + Power Spectral Density (PSD)
_ = epochs[trial_idx].copy().filter(8, 32).plot_psd(show=False)

# NOTE by using copy(), the actual epoch remains unfiltered

# Power Spectral Density (PSD)
bands = {
    'Delta (0-4 Hz)': (0, 4), 'Theta (4-8 Hz)': (4, 8),
    'Alpha (8-12 Hz)': (8, 12), 'Beta (12-30 Hz)': (12, 30),
    'Gamma (30-45 Hz)': (30, 45)}
_ = epochs[trial_idx].plot_psd_topomap(bands, show=False)


# Here a Morlet wavelet is used to obtain a spectro-temporal representation (spectrogram), rather than taking a Short-Time Fourier Transform (STFT).
# Wavelet transforms tend to work better for short time segments (and the epochs are only 4.5s)
freqs = np.geomspace(4, 128, 16)
epochs_trf = epochs.compute_tfr('morlet', freqs)

# Plot spectrogram (for central channels only, averaged)
plt_picks = std2bio_dct['Cz']
epochs_trf[trial_idx].pick(plt_picks).plot(combine='mean')

# Compute PSD in small time window (0.2-0.7s) and small frequency range (1-16Hz) 
psds = epochs.copy().crop(tmin=0.2, tmax=0.7).compute_psd(fmin=1, fmax=16)

# Plot PSD for central channels only
plt_picks = std2bio_dct['Cz']

# Create figure
plt.figure(figsize=(10, 6))

# One (average) PSD per "mode"
for mode in mode_dct.keys():
    
    psds_mode = psds[mode].pick(plt_picks) # Pick channels to plot
    psds_mean = psds_mode.get_data().mean(axis=1)  # Average over selected channels for each epoch
    psd_mean = psds_mean.mean(axis=0)  # Average over epochs
    psd_sem = stats.sem(psds_mean, axis=0) # Standard error across epochs for CI

    # Plot mean PSD with CI as shaded area
    plt.plot(psds.freqs, psd_mean, label=mode)
    plt.fill_between(psds.freqs, psd_mean - psd_sem, psd_mean + psd_sem, alpha=0.1)

# Customize plot
plt.xlabel('Frequency (Hz)')
plt.ylabel('Power Spectral Density (dB)')
plt.title('Average PSD per Mode with Confidence Intervals')
plt.legend(loc='upper right')
plt.show()

# Compute PSD in small time window (0.2-0.7s) and small frequency range (1-16Hz) 
psds = epochs.copy().crop(tmin=0.2, tmax=0.7).compute_psd(fmin=1, fmax=16)

# Plot PSD for central channels only
plt_picks = std2bio_dct['Cz']

# Create figure
plt.figure(figsize=(10, 6))

# One (average) PSD per "mode/task"
for label in epochs.event_id.keys():
    
    psds_label = psds[label].pick(plt_picks) # Pick channels to plot
    psds_mean = psds_label.get_data().mean(axis=1)  # Average over selected channels for each epoch
    psd_mean = psds_mean.mean(axis=0)  # Average over epochs
    psd_sem = stats.sem(psds_mean, axis=0) # Standard error across epochs for CI

    # Plot mean PSD with CI as shaded area
    plt.plot(psds.freqs, psd_mean, label=label)
    plt.fill_between(psds.freqs, psd_mean - psd_sem, psd_mean + psd_sem, alpha=0.1)

# Customize plot
plt.xlabel('Frequency (Hz)')
plt.ylabel('Power Spectral Density (dB)')
plt.title('Average PSD per Label with Confidence Intervals')
plt.legend(loc='upper right')
plt.show()


# Loading data
load_eegs = False # store individual trials in variable
load_evokeds = True # store averaged trials in variable

# Define filter 
# NOTE enforcing a lowerbound (eg. 1Hz) may lead to FIR filters longer than epoch
doFilter = True
f_lb, f_ub = None, 64 # assuming frequencies above 64 Hz are not interesting
fir_design = 'firwin' # firwin: Finite Impulse Response (FIR) filter design using the window method

# eeg: trials (per subject and session)
# evokeds_cond: average over trials per condition (mode/task)
# evokeds_task: average over trials per task 
# evokeds_mode: average over trials per mode 
eegs = {(sub, ses): [] for (sub, ses) in product(subjects, sessions)}
evokeds_cond = {c: [] for c in conditions}
evokeds_mode = {c: [] for c in modes}
evokeds_task = {c: [] for c in tasks}

for sub, ses in itertools.product(subjects, sessions):
    print(f'Loading subject {sub}, session {ses}')
    epochs, _, _, events = utils.load_mne(data_dir, sub, ses)
    if doFilter: epochs.filter(f_lb, f_ub, fir_design=fir_design) # apply filter
    epochs.set_montage(mne.channels.make_standard_montage("biosemi128"))
    epochs.events = utils.update_events(events, vdct)
    epochs.event_id = kdct
    # mean response per condition for subject
    if load_eegs: eegs[(sub, ses)].append(epochs) 
    for mode, task in product(modes, tasks): 
        c = '/'.join([task, mode])
        v = epochs[c].average()
        evokeds_cond[c].append(v)
    for c in modes: 
        evokeds_mode[c].append(epochs[c].average()) 
    for c in tasks: 
        evokeds_task[c].append(epochs[c].average()) 


logging.info(f'conditions: {evokeds_cond.keys()}')
logging.info(f'modes: {evokeds_mode.keys()}')
logging.info(f'tasks: {evokeds_task.keys()}')

# grand average (over subjects and sessions) per condition, per mode, per task
ga_evokeds_cond = {c: mne.grand_average(e) for c, e in evokeds_cond.items()}
ga_evokeds_mode = {mode: mne.grand_average(e) for mode, e in evokeds_mode.items()}
ga_evokeds_task = {task: mne.grand_average(e) for task, e in evokeds_task.items()}


# plot average over all channels
plot_picks = std2bio_dct['Cz'] # 'all'
plot_args = dict(picks=plot_picks, ylim=dict(eeg=[-5, 5]), show=False)
_ = mne.viz.plot_compare_evokeds(evokeds_mode, combine='mean', **plot_args)


# average over all channels
groups = {'mean-all-channels': mne.pick_channels(ch_names, ch_names)}
allch_ga_mode_evokeds = {}
for c, e in ga_evokeds_mode.items():
    allch_ga_mode_evokeds[c] = mne.channels.combine_channels(e, groups, method='mean')
    
# plot average over all channels
plot_picks = ['mean-all-channels']
plot_args = dict(picks=plot_picks, ylim=dict(eeg=[-5, 5]), show=False)
_ = mne.viz.plot_compare_evokeds(allch_ga_mode_evokeds, **plot_args)


regions = ['Frontal', 'Central', 'Temporal', 'Parietal', 'Occipital']
nregions = len(regions)



# average over grouped channels
grch_ga_mode_evokeds = {}
for c, e in ga_evokeds_mode.items():
    grch_ga_mode_evokeds[c] = mne.channels.combine_channels(e, std_groups, method='mean')
    
# plot average over all channels
plt.rcParams.update({'axes.titlesize': 64, 'lines.linewidth': 5, 
                     'legend.fontsize': 32, }) 
fig, axs = plt.subplots(nregions, 1, figsize=(3*8, nregions*8))
for j, region in enumerate(regions):
    plot_picks = [region]
    plot_args = dict(picks=plot_picks, ylim=dict(eeg=[-5, 5]), show=False, legend="upper right")
    _ = mne.viz.plot_compare_evokeds(grch_ga_mode_evokeds, axes=axs[j], **plot_args)



# all channels
plot_picks = ch_names
plot_args = dict(picks=plot_picks, spatial_colors=True, ylim=dict(eeg=[-10, 10]), show=False)
fig, axs = plt.subplots(ntasks, 1, figsize=(ntasks*8, nmodes*8))
m = 'Imagined'
for (j, t) in enumerate(tasks):
    evk = ga_evokeds_cond['/'.join([t, m])]
    evk.set_montage(mne.channels.make_standard_montage("biosemi128"))
    _ = evk.plot(**plot_args, axes=axs[j], titles=dict(eeg=(m)))


# times at which topology is shown
times = [0, 0.2, 0.3, 0.3+0.5, 2, 3, 4] # default: 'peaks'

# plot 
plt.rcParams.update({'axes.titlesize': 16, 'lines.linewidth': 5, 
                     'legend.fontsize': 12, }) 
ts_args = dict(picks=plot_picks, spatial_colors=True, ylim=dict(eeg=[-10, 10]), )
plot_args = dict(times=times, picks=plot_picks, show=False, ts_args=ts_args) 

for (i, t), (j, m) in itertools.product(enumerate(tasks), enumerate(modes)):
    evk = ga_evokeds_cond['/'.join([t, m])]
    evk.set_montage(mne.channels.make_standard_montage("biosemi128"))
    if len(axs.shape) > 1:
        fig = evk.plot_joint(**plot_args, title='/'.join([t, m]))
    else:
        fig = evk.plot_joint(**plot_args, title='/'.join([t, m]))


# load epoched EEG for single subject/session
subject_idx, session_idx = 1, 1
epochs, _, _, events = utils.load_mne(data_dir, subject_idx, session_idx)
epochs.set_montage(mne.channels.make_standard_montage("biosemi128"))
epochs.events = utils.update_events(events, vdct)
epochs.event_id = kdct


# see https://mne.tools/dev/auto_tutorials/machine-learning/50_decoding.html

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from mne.decoding import (
    CSP,
    LinearModel,
    Scaler,
    Vectorizer,
    cross_val_multiscore,
)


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



