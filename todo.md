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
2. 