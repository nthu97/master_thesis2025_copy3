# channel_mapping.py
import mne
from utils import closest_channels

def setup_montages():
    """Setup and return both biosemi and standard montages."""
    biosemi_montage = mne.channels.make_standard_montage("biosemi128")
    biosemi = biosemi_montage.get_positions()['ch_pos']
    
    standard_montage = mne.channels.make_standard_montage("standard_1020")
    standard = standard_montage.get_positions()['ch_pos']
    
    return biosemi_montage, standard_montage, biosemi, standard

def create_channel_mappings(biosemi, standard, ch_names):
    """Create various channel mappings and groupings."""
    # Closest channel mapping
    std_dct, bio2std_dct = closest_channels(biosemi, standard)
    
    # Group per 10-20 channel
    std2bio_dct = {ch_std: [] for ch_std in bio2std_dct.values()}
    for ch_bio, ch_std in bio2std_dct.items():
        std2bio_dct[ch_std].append(ch_bio)
        
    # Region grouping
    region_dct = {
        'F': 'Frontal', 'C': 'Central', 'T': 'Temporal',
        'P': 'Parietal', 'O': 'Occipital', 'I': 'Inion',
        'A': 'Auricular'
    }
    
    std_groups = {region: [] for region in region_dct.values()}
    for ch_std, ch_bio in std2bio_dct.items():
        std_groups[region_dct[ch_std[0]]].extend(
            mne.pick_channels(ch_names, include=ch_bio))
    
    return bio2std_dct, std2bio_dct, std_groups

def create_picks_dict(ch_names):
    """Create dictionary of channel picks for different analyses."""
    picks_dict = {
        'ch-all': ch_names,
        'ch<5': [ch_name for ch_name in ch_names if int(ch_name[1:]) < 5],
        'temporal-L': [
            'D8', 'D9', 'D10', 
            'D23', 'D22', 'D21', 
            'D24', 'D25', 'D26'
        ],
        'temporal-R': [
            'B27', 'B28', 'B29', 
            'B26', 'B25', 'B24', 
            'B14', 'B15', 'B16'
        ]
    }
    return picks_dict