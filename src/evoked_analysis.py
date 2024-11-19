import itertools
import logging
import matplotlib.pyplot as plt
import mne
from config import DATA_DIR, subjects, sessions, conditions, modes, tasks, std2bio_dct, std_groups, ch_names
from data_loading import load_single_session
from utils import update_events, merge_dicts

# evoked_analysis.py
"""
# Evoked Potentials (Event Related Potentials, ERPs) 

In MNE, the Evoked objects are created by averaging epochs contained in an Epochs object.
Here, we conpute the average response for a number of conditions:
1. per mode/task (= 12 averages)
2. per mode (= 3 averages)
3. per task (= 4 averages)

Note 'task' simply means the word spoken, imagined or visualized here.

"""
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
    epochs, events = load_single_session(sub, ses)
    if doFilter: epochs.filter(f_lb, f_ub, fir_design=fir_design) # apply filter
    epochs.set_montage(mne.channels.make_standard_montage("biosemi128"))
    epochs.events = update_events(events, vdct)
    epochs.event_id = merge_dicts(TASK_DICT, MODE_DICT)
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

### Grand averages = Evoked responses over subjects and sessions
# grand average (over subjects and sessions) per condition, per mode, per task
ga_evokeds_cond = {c: mne.grand_average(e) for c, e in evokeds_cond.items()}
ga_evokeds_mode = {mode: mne.grand_average(e) for mode, e in evokeds_mode.items()}
ga_evokeds_task = {task: mne.grand_average(e) for task, e in evokeds_task.items()}

### Evoked potentials per mode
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


### Evoked potentials per mode, averaged per brain region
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


### Evoked potentials per task, mode = Imagined
# all channels
plot_picks = ch_names
plot_args = dict(picks=plot_picks, spatial_colors=True, ylim=dict(eeg=[-10, 10]), show=False)
fig, axs = plt.subplots(ntasks, 1, figsize=(ntasks*8, nmodes*8))
m = 'Imagined'
for (j, t) in enumerate(tasks):
    evk = ga_evokeds_cond['/'.join([t, m])]
    evk.set_montage(mne.channels.make_standard_montage("biosemi128"))
    _ = evk.plot(**plot_args, axes=axs[j], titles=dict(eeg=(m)))

### Evoked potentials per task/mode, with topoplot 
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


