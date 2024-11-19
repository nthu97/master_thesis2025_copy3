# exploration.py
### Inspect a single epoch
# Plot the raw EEG

# show single epoch = trial
trial_idx = 0
epochs[trial_idx].plot(events=events) 


## Plot the Power Spectral Density (PSD) per channel
# Power Spectral Density (PSD)
_ = epochs[trial_idx].plot_psd(show=False)


## Plot the Power Spectral Density (PSD) per channel, after band-pass filtering
# Band-pass filter + Power Spectral Density (PSD)
_ = epochs[trial_idx].copy().filter(8, 32).plot_psd(show=False)

# NOTE by using copy(), the actual epoch remains unfiltered


## Plot the Power Spectral Density (PSD), integrated over frequency bands, on a scalp (topomap)
# Power Spectral Density (PSD)
bands = {
    'Delta (0-4 Hz)': (0, 4), 'Theta (4-8 Hz)': (4, 8),
    'Alpha (8-12 Hz)': (8, 12), 'Beta (12-30 Hz)': (12, 30),
    'Gamma (30-45 Hz)': (30, 45)}
_ = epochs[trial_idx].plot_psd_topomap(bands, show=False)



## Plot the spectrogram for selected channels, obtained using a Wavelet transform
# Here a Morlet wavelet is used to obtain a spectro-temporal representation (spectrogram), rather than taking a Short-Time Fourier Transform (STFT).
# Wavelet transforms tend to work better for short time segments (and the epochs are only 4.5s)
freqs = np.geomspace(4, 128, 16)
epochs_trf = epochs.compute_tfr('morlet', freqs)



## Plot spectrogram (for central channels only, averaged)
plt_picks = std2bio_dct['Cz']
epochs_trf[trial_idx].pick(plt_picks).plot(combine='mean')














### Inspect the distribution over epochs 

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