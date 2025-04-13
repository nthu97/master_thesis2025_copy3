2hz -> 0.5 Hz

bad channel detection per epoch
Keep count of bad channels 

Cut epochs properly



Have joint plot of xy time series and for some interesting time points show topomap as well
do it as well as amplitudes as power in a frequency band 
first for some cherrypicked subject, then for all subject





1. new preprocessing (running filters, ica )
2. cut the epochs properly
3.* bad channel per epoch (correlation, deviation and ransac?)
1. joint plot broadband amplitudę (average over epochs)
2. joint plot broadband - power per frequency band 
3. join plot broadband amp. (average over subjects)
4. joint plot broadband 
5. for the above baseline isnt needed (? maybe for power)


choose the baselines:
1. average the rest
2. subtract from inner / performer


variability over epochs for subject
variability over everything for group


second separate analysis with choosing wrong targets as baseline



ideas
- plot the visual evoked potentials corresponding to the red light flashing
- plot the variability (for amplitudes?)

: checking if there is ERP of noticing the correct trial

MAKE SURE THE EPOCHS ARE CORRECTLY CUT!



NEXT MEETING

1. bad channels epoch wise - should I just reject RANSAC? or do it with some kind of threshold for the whole data?
 - ignore for now
2. PSD calculation with 0.5s epochs - wavelet length etc. - how to do it







1. PSD should be fine from 2Hz



2. ERP per channel with topoplot (https://mne.tools/stable/auto_tutorials/epochs/20_visualize_epochs.html)(plot_topo_image)

1. change tmin and tmax to be longer (  )




Frontiers
https://www.frontiersin.org › fnins.2021.721387 › full
by S Olsen · 2021 · Cited by 24 — The movement-related cortical potential (MRCP) is an event-related potential that can be recorded over various centroparietal brain regions ...

Check literature 


Compute 
- for amplitude average per channels


1. consider rest trial as baseline
2. consider some time (1s?) before the trial 


1. Start with contrast with resting trials 




I. ERP on topoplot per channel - no baseline
II. PSD - in the end there should be topoplot of PSDs (inner speech psd - just looking psd) (Inner PSD MINUS JL PSD)
II. PSD perf- in the end there should be topoplot of PSDs (performed speech psd - just looking psd) (Perf PSD MINUS JL PSD)
III. Spectrogram - same as above, two ways:
    a. don't keep the time information meaning for each trial, e.g. for first second subtract first second of rest period
    dimensions of baseline:
        time, freq, channels
    b. keep the time information for just looking (subtract the average over trials per channel)
        freq, channels







=============
07.04

- Check if its possible to disable the interpretation of the values further than last electrode


IN PSD topomaps per freq band (alpha, beta, gamma, high gamma)


1. PSD bands in time
2. Spectrograms averaged among subjects
[0, 0.1, 0.2, 0.3, 0.4, 0.5]
can be taken from spectrogram (avg over band, just take a sample, no need to average over time)
3. Add variability over subjects (plot variability of PSD on a separate topomap)

4.
 https://www.fieldtriptoolbox.org/tutorial/stats/cluster_permutation_freq/
Goal: find clusters of channels that are significantly different in power per frequency band between the conditions (inner vs rest) and (perf vs rest) and (inner vs perf) in some specific time frame.

5. Given all the above, how do you interpret the results (conclusions, papers)
6. Think about classification