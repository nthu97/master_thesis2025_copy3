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


1. PSD bands in time - still todo
2. Spectrograms averaged among subjects
[0, 0.1, 0.2, 0.3, 0.4, 0.5]
can be taken from spectrogram (avg over band, just take a sample, no need to average over time)
3. Add variability over subjects (plot variability of PSD on a separate topomap)
4.
 https://www.fieldtriptoolbox.org/tutorial/stats/cluster_permutation_freq/
Goal: find clusters of channels that are significantly different in power per frequency band between the conditions (inner vs rest) and (perf vs rest) and (inner vs perf) in some specific time frame.
PSDs channel - wise? - basically power in frequency band.

Alternative:  
(Visually inspect some channels)
Paired test

5. Given all the above, how do you interpret the results (conclusions, papers)
6. Think about classification






Notes:
F2 12-25Hz just after onset
 CP3/CP1/C1/C3 AREA (probably varies among subjects, but its rather prominent)
P4 
Fz - endings?
Is there something wrong at 40Hz? It seems like every single spectrogram has a vertical line at 40Hz, even when taking classes randomly
thesis plan?



PSD Topoplot;
try - power.get_data() - average after making it in dB scale. - should clean up the plot from outliers

Rerun with (3s) epochs


1. Abstr, intro
2. Methods
. Experimental paradigms
. 
2. Analysis
3. Decoding 
4. Conclusions
5. 
(make figures separately for thesis text)


tips for deep learning / ML:
1. preprocessing differences
2. dont necessarily work with 1kHz
3. EEGNet
4. papers about augmenting EEG


Classic ML:
1. research what should be used
2. CSP
3. first split into bands and do CSP per band
4. RF Classifier



DACB Paper:
https://www.mdpi.com/2076-3425/14/12/1289
DACB epilepsy
https://www.nature.com/articles/s41598-025-90315-6

BiLSTM and SqueezeNet With Transfer Learning for EEG Motor Imagery Classification: Validation With Own Dataset
https://ieeexplore.ieee.org/document/10299624


(EEGNet https://arxiv.org/abs/1611.08024)



Big EEG datasets:
https://isip.piconepress.com/projects/nedc/html/tuh_eeg/






TO CHECK:
AUGMENTATION OF TRAIN SET ONLY

Do the classification with the whole 3 seconds repetitions.

Do from 0.5 s to 3s with 
- averaging
- concatenation

1. Some model with my own features
2. CSP



Put models into methodology

then have chapters with results
Results 
   - What is the goal of the chapter?
   - what is my training/test set?
   - 2 scenarios (0.5s / 3s)

Chose crossval for test
 - 




Decoding Covert Speech from EEG Using a Functional Areas Spatio-Temporal Transformer

https://arxiv.org/html/2504.03762v1




===============================================
1. Why are differences between perf v. inner speech but not too many in inner v. rest

2. Perm test guess: CP region 


3. Add more rest periods

4. Describe differences (they are there, but there is no theoretical framework to explain it) but its related to task

do:

a. perm test per freq band - easier to interpret + visually find differences between subjects
b. perm test on a spectrogram.



1. 3s trials instead of 0.5s
2. add the additional rest period when looking - maybe 0.5s ones
3. perm test



=====================================
1. Add adjacency!
https://mne.tools/stable/generated/mne.stats.permutation_cluster_test.html

- Change the matrix 

Add freq dimension instead of bands


2. Check the spectrogram averaging
    - use average in log space instead of averaging before log ()
    - lines ~1400 average after the log


==============================================
13.06
3. Do permutation tests subject-wise make sense 
4. Can I add longer spectrograms? for whole ~30s
5. Can I record more experiments for specific subject to see if they are repeatable







If you want to perform perm test you will 


cluster perm analysis per subject
on subject level we use grand average of the responses 


we could either put each trial individually or grand avg over trials
if we do across subjects we use average response per subject, 
within subjects it can be per trial

dont waste too much time on this, we are interested in decoding performances

subject-wise models:
deep learning simple models

if results not good, train on all and finetune on one


Information entropy or band power ratio differences 

simple method: extract feature per channel and concatenate to SVM

spatial filtering technique - dim. reduction from 64 channels to 2-3 channels


P006
look at grand average 

P007



NEXT TIME:
- prepare introduction powerpoint that reiterates what I am doing (preprocessing) - do quick code review of what function am I using 
- why isn't it smoother in averaged 
- lower dimensions of spectrogram
- progress on the thesis chapters etc.
we asked you 

======================

rest averaged to be trial only, not 2s before and 2s after

- PSD instead of wavelets

filter low frequencies before ERPs?
1- 15 Hz

what to look for in ERPs?

very low freq range for motor? but for occipital something 

- Visual erp
- P300?
- Motor related erps

delete ERP topoplot


PSD topoplot 
- Change 

topoplot with PSD 
- make sure to average them in dB space
- plot PSD every 100ms


channels x time x beta-band
PSD values

02.07-13.07

current todo
- fix ERPs
- add PSDs


Do the visual ERPs for every 0.5s
-0.2 +0.5 - plot occipital channels
Compare occipital vs central

Then for the others 
-4 to 0

and for motor 0.1 to 2Hz or 5Hz

Change the "0" on graph to cue onset




0.5 to 2Hz for motor (power increase in very low frequencies)



maybe for decoding check if we get the -5 to -3 or 0 to 2 classification?



in ERP style plot simply for that channel, plot power over time for a single channel, if it turns out interesting?

=============
- same split for DL and ML ()
- do feature selection on validation set
- more features = harder to explain
- - 