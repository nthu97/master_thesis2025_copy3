import mne
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, PillowWriter
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')
import sys
sys.setrecursionlimit(100000)
def create_psd_video_with_events(raw, events=None, beta_band=(13, 30), window_length=1.0, overlap=0.9, 
                                output_path="beta_psd_video.mp4", fps=10, dpi=100,
                                vmin=None, vmax=None, cmap='viridis'):
    """
    Create a video showing the evolution of beta band PSD over time with event indicators.
    
    Parameters
    ----------
    raw : mne.io.Raw
        The raw EEG data
    events : np.ndarray, optional
        Events array from MNE (n_events, 3). If None, no events will be shown.
    beta_band : tuple, optional
        Frequency range for beta band (fmin, fmax) in Hz. Default is (13, 30).
    window_length : float, optional
        Length of each time window in seconds. Default is 1.0.
    overlap : float, optional
        Overlap between consecutive windows (0-1). Default is 0.9.
    output_path : str, optional
        Path to save the output video. Default is "beta_psd_video.mp4".
    fps : int, optional
        Frames per second for the video. Default is 10.
    dpi : int, optional
        Resolution of the video frames. Default is 100.
    vmin, vmax : float, optional
        Color scale limits. If None, will be auto-calculated.
    cmap : str, optional
        Colormap for the topographic maps. Default is 'viridis'.
    
    Returns
    -------
    str
        Path to the created video file
    """
    
    print("Creating beta band PSD video with event indicators...")
    print(f"Beta band: {beta_band[0]}-{beta_band[1]} Hz")
    print(f"Window length: {window_length}s, Overlap: {overlap*100}%")
    
    # Get EEG channels only
    eeg_picks = mne.pick_types(raw.info, eeg=True, exclude='bads')
    raw_eeg = raw.copy().pick(eeg_picks)
    
    # Calculate sampling parameters
    sfreq = raw_eeg.info['sfreq']
    window_samples = int(window_length * sfreq)
    step_samples = int(window_samples * (1 - overlap))
    
    # Calculate total duration and number of windows
    total_samples = len(raw_eeg.times)
    n_windows = (total_samples - window_samples) // step_samples + 1
    
    print(f"Total duration: {total_samples/sfreq:.1f}s")
    print(f"Number of windows: {n_windows}")
    print(f"Video duration: {n_windows/fps:.1f}s")
    
    # Print event information
    if events is not None:
        print(f"Events found: {len(events)}")
        unique_events = np.unique(events[:, 2])
        print(f"Event types: {unique_events}")
    
    # Pre-calculate all PSDs to determine global color scale
    print("Pre-calculating PSDs for color scaling...")
    all_beta_powers = []
    
    for i in range(0, min(50, n_windows)):  # Sample first 50 windows for scaling
        start_sample = i * step_samples
        end_sample = start_sample + window_samples
        
        if end_sample > total_samples:
            break
            
        # Extract window data
        window_data = raw_eeg.get_data(start=start_sample, stop=end_sample)
        
        # Create temporary Raw object for this window
        temp_info = raw_eeg.info.copy()
        temp_raw = mne.io.RawArray(window_data, temp_info)
        
        # Calculate PSD using Welch method
        psd = temp_raw.compute_psd(method='welch', fmin=beta_band[0], fmax=beta_band[1], 
                                   n_fft=min(1024, window_samples), verbose=False)
        
        # Average across frequency band
        beta_power = np.mean(psd.get_data(), axis=1)
        all_beta_powers.append(beta_power)
    
    # Set global color scale if not provided
    if vmin is None or vmax is None:
        all_powers = np.concatenate(all_beta_powers)
        if vmin is None:
            vmin = np.percentile(all_powers, 5)
        if vmax is None:
            vmax = np.percentile(all_powers, 95)
    
    print(f"Color scale: {vmin:.2e} to {vmax:.2e}")
    
    # Set up the figure
    fig, ax = plt.subplots(figsize=(8, 6))
    plt.subplots_adjust(left=0.1, right=0.85, top=0.9, bottom=0.1)
    
    # Create colorbar axis
    cbar_ax = fig.add_axes([0.87, 0.1, 0.03, 0.8])
    
    # Set up video writer
    output_path = Path(output_path)
    if output_path.suffix.lower() == '.gif':
        writer = PillowWriter(fps=fps)
    else:
        writer = FFMpegWriter(fps=fps, bitrate=1800)
    
    print(f"Starting video creation: {output_path}")
    
    with writer.saving(fig, str(output_path), dpi=dpi):
        for i in range(n_windows):
            start_sample = i * step_samples
            end_sample = start_sample + window_samples
            
            if end_sample > total_samples:
                break
            
            # Calculate current sample and time
            current_sample = start_sample
            current_time = start_sample / sfreq
            
            # Extract window data
            window_data = raw_eeg.get_data(start=start_sample, stop=end_sample)
            
            # Create temporary Raw object for this window
            temp_info = raw_eeg.info.copy()
            temp_raw = mne.io.RawArray(window_data, temp_info)
            
            # Calculate PSD
            psd = temp_raw.compute_psd(method='welch', fmin=beta_band[0], fmax=beta_band[1], 
                                       n_fft=min(1024, window_samples), verbose=False)
            
            # Average across frequency band to get single value per channel
            beta_power = np.mean(psd.get_data(), axis=1)
            
            # Clear previous plot
            ax.clear()
            cbar_ax.clear()
            
            # Create topomap
            im, _ = mne.viz.plot_topomap(
                beta_power, 
                psd.info, 
                axes=ax,
                vlim=(vmin, vmax),
                cmap=cmap,
                show=False,
                extrapolate="local",
                contours=6,
                outlines='head'
            )
            
            # Add colorbar
            cbar = plt.colorbar(im, cax=cbar_ax)
            cbar.set_label('Power (µV²/Hz)', fontsize=10)
            
            # Check for events in current time window
            event_text = ""
            title_color = 'black'  # Default title color
            background_color = 'white'  # Default background
            
            if events is not None:
                # Find events within current sample window
                window_start_sample = current_sample
                window_end_sample = current_sample + window_samples
                
                # Find events in current window (using sample numbers directly)
                events_in_window = []
                for j in range(len(events)):
                    event_sample = events[j, 0]
                    event_code = events[j, 2]
                    if window_start_sample <= event_sample <= window_end_sample:
                        events_in_window.append((event_sample, event_code))
                
                # Create event text and color
                if events_in_window:
                    event_codes_in_window = [code for _, code in events_in_window]
                    unique_codes = list(set(event_codes_in_window))
                    
                    if len(unique_codes) == 1:
                        event_text = f" [Event: {unique_codes[0]}]"
                    else:
                        event_text = f" [Events: {', '.join(map(str, unique_codes))}]"
                    
                    title_color = 'red'  # Highlight when events are present
                    # Change figure background to light yellow when events occur
                    fig.patch.set_facecolor('#ffffcc')
                else:
                    fig.patch.set_facecolor('white')  # Normal background
            
            # Set title with current sample and event info
            title_text = f'Beta Band PSD ({beta_band[0]}-{beta_band[1]} Hz)\nSample: {current_sample} (Time: {current_time:.2f}s){event_text}'
            ax.set_title(title_text, fontsize=12, color=title_color, weight='bold' if event_text else 'normal')
            
            # Add frame to video
            writer.grab_frame()
            
            # Print progress
            if (i + 1) % 50 == 0 or i == n_windows - 1:
                progress = (i + 1) / n_windows * 100
                print(f"Progress: {progress:.1f}% ({i+1}/{n_windows} frames)")
    
    plt.close(fig)
    print(f"Video saved to: {output_path}")
    return str(output_path)
    """
    Create a video showing the evolution of beta band PSD over time using topographic maps.
    
    Parameters
    ----------
    raw : mne.io.Raw
        The raw EEG data
    beta_band : tuple, optional
        Frequency range for beta band (fmin, fmax) in Hz. Default is (13, 30).
    window_length : float, optional
        Length of each time window in seconds. Default is 1.0.
    overlap : float, optional
        Overlap between consecutive windows (0-1). Default is 0.9.
    output_path : str, optional
        Path to save the output video. Default is "beta_psd_video.mp4".
    fps : int, optional
        Frames per second for the video. Default is 10.
    dpi : int, optional
        Resolution of the video frames. Default is 100.
    vmin, vmax : float, optional
        Color scale limits. If None, will be auto-calculated.
    cmap : str, optional
        Colormap for the topographic maps. Default is 'viridis'.
    
    Returns
    -------
    str
        Path to the created video file
    """
    
    print("Creating beta band PSD video...")
    print(f"Beta band: {beta_band[0]}-{beta_band[1]} Hz")
    print(f"Window length: {window_length}s, Overlap: {overlap*100}%")
    
    # Get EEG channels only
    eeg_picks = mne.pick_types(raw.info, eeg=True, exclude='bads')
    raw_eeg = raw.copy().pick(eeg_picks)
    
    # Calculate sampling parameters
    sfreq = raw_eeg.info['sfreq']
    window_samples = int(window_length * sfreq)
    step_samples = int(window_samples * (1 - overlap))
    
    # Calculate total duration and number of windows
    total_samples = len(raw_eeg.times)
    n_windows = (total_samples - window_samples) // step_samples + 1
    
    print(f"Total duration: {total_samples/sfreq:.1f}s")
    print(f"Number of windows: {n_windows}")
    print(f"Video duration: {n_windows/fps:.1f}s")
    
    # Pre-calculate all PSDs to determine global color scale
    print("Pre-calculating PSDs for color scaling...")
    all_beta_powers = []
    
    for i in range(0, min(50, n_windows)):  # Sample first 50 windows for scaling
        start_sample = i * step_samples
        end_sample = start_sample + window_samples
        
        if end_sample > total_samples:
            break
            
        # Extract window data
        window_data = raw_eeg.get_data(start=start_sample, stop=end_sample)
        
        # Create temporary Raw object for this window
        temp_info = raw_eeg.info.copy()
        temp_raw = mne.io.RawArray(window_data, temp_info)
        
        # Calculate PSD using Welch method
        psd = temp_raw.compute_psd(method='welch', fmin=beta_band[0], fmax=beta_band[1], 
                                   n_fft=min(1024, window_samples), verbose=False)
        
        # Average across frequency band
        beta_power = np.mean(psd.get_data(), axis=1)
        all_beta_powers.append(beta_power)
    
    # Set global color scale if not provided
    if vmin is None or vmax is None:
        all_powers = np.concatenate(all_beta_powers)
        if vmin is None:
            vmin = np.percentile(all_powers, 5)
        if vmax is None:
            vmax = np.percentile(all_powers, 95)
    
    print(f"Color scale: {vmin:.2e} to {vmax:.2e}")
    
    # Set up the figure
    fig, ax = plt.subplots(figsize=(8, 6))
    plt.subplots_adjust(left=0.1, right=0.85, top=0.9, bottom=0.1)
    
    # Create colorbar axis
    cbar_ax = fig.add_axes([0.87, 0.1, 0.03, 0.8])
    
    # Set up video writer
    output_path = Path(output_path)
    if output_path.suffix.lower() == '.gif':
        writer = PillowWriter(fps=fps)
    else:
        writer = FFMpegWriter(fps=fps, bitrate=1800)
    
    print(f"Starting video creation: {output_path}")
    
    with writer.saving(fig, str(output_path), dpi=dpi):
        for i in range(n_windows):
            start_sample = i * step_samples
            end_sample = start_sample + window_samples
            
            if end_sample > total_samples:
                break
            
            # Calculate current time
            current_time = start_sample / sfreq
            
            # Extract window data
            window_data = raw_eeg.get_data(start=start_sample, stop=end_sample)
            
            # Create temporary Raw object for this window
            temp_info = raw_eeg.info.copy()
            temp_raw = mne.io.RawArray(window_data, temp_info)
            
            # Calculate PSD
            psd = temp_raw.compute_psd(method='welch', fmin=beta_band[0], fmax=beta_band[1], 
                                       n_fft=min(1024, window_samples), verbose=False)
            
            # Average across frequency band to get single value per channel
            beta_power = np.mean(psd.get_data(), axis=1)
            
            # Clear previous plot
            ax.clear()
            cbar_ax.clear()
            
            # Create topomap
            im, _ = mne.viz.plot_topomap(
                beta_power, 
                psd.info, 
                axes=ax,
                vlim=(vmin, vmax),
                cmap=cmap,
                show=False,
                contours=6,
                outlines='head'
            )
            
            # Add colorbar
            cbar = plt.colorbar(im, cax=cbar_ax)
            cbar.set_label('Power (µV²/Hz)', fontsize=10)
            
            # Check for events in current time window
            event_text = ""
            event_color = 'black'  # Default title color
            
            if 'events' in locals() or 'events' in globals():
                # Find events within current time window
                window_start_time = current_time
                window_end_time = current_time + window_length
                
                # Convert event samples to time
                event_times = events[:, 0] / raw_eeg.info['sfreq']
                event_codes = events[:, 2]
                
                # Find events in current window
                events_in_window = []
                for i, event_time in enumerate(event_times):
                    if window_start_time <= event_time <= window_end_time:
                        events_in_window.append((event_time, event_codes[i]))
                
                # Create event text and color
                if events_in_window:
                    event_codes_in_window = [code for _, code in events_in_window]
                    unique_codes = list(set(event_codes_in_window))
                    
                    if len(unique_codes) == 1:
                        event_text = f" [Event: {unique_codes[0]}]"
                    else:
                        event_text = f" [Events: {', '.join(map(str, unique_codes))}]"
                    
                    event_color = 'red'  # Highlight when events are present
            
            # Set title with current time and event info
            title_text = f'Beta Band PSD ({beta_band[0]}-{beta_band[1]} Hz)\nTime: {current_time:.1f}s{event_text}'
            ax.set_title(title_text, fontsize=12, color=event_color)
            
            # Add frame to video
            writer.grab_frame()
            
            # Print progress
            if (i + 1) % 50 == 0 or i == n_windows - 1:
                progress = (i + 1) / n_windows * 100
                print(f"Progress: {progress:.1f}% ({i+1}/{n_windows} frames)")
    
    plt.close(fig)
    print(f"Video saved to: {output_path}")
    return str(output_path)


def create_psd_video_multiple_bands(raw, bands=None, window_length=1.0, overlap=0.9,
                                    output_path="multi_band_psd_video.mp4", fps=10, dpi=100):
    """
    Create a video showing multiple frequency bands in subplots.
    
    Parameters
    ----------
    raw : mne.io.Raw
        The raw EEG data
    bands : dict, optional
        Dictionary with band names as keys and (fmin, fmax) tuples as values.
        Default is {'Alpha': (8, 12), 'Beta': (13, 30), 'Gamma': (30, 45)}.
    window_length : float, optional
        Length of each time window in seconds. Default is 1.0.
    overlap : float, optional
        Overlap between consecutive windows (0-1). Default is 0.9.
    output_path : str, optional
        Path to save the output video.
    fps : int, optional
        Frames per second for the video. Default is 10.
    dpi : int, optional
        Resolution of the video frames. Default is 100.
    
    Returns
    -------
    str
        Path to the created video file
    """
    
    if bands is None:
        bands = {
            'Alpha': (8, 12),
            'Beta': (13, 30), 
            'Gamma': (30, 45)
        }
    
    print("Creating multi-band PSD video...")
    print(f"Bands: {bands}")
    
    # Get EEG channels only
    eeg_picks = mne.pick_types(raw.info, eeg=True, exclude='bads')
    raw_eeg = raw.copy().pick(eeg_picks)
    
    # Calculate sampling parameters
    sfreq = raw_eeg.info['sfreq']
    window_samples = int(window_length * sfreq)
    step_samples = int(window_samples * (1 - overlap))
    total_samples = len(raw_eeg.times)
    n_windows = (total_samples - window_samples) // step_samples + 1
    
    # Pre-calculate PSDs for color scaling
    print("Pre-calculating PSDs for color scaling...")
    band_powers = {band: [] for band in bands.keys()}
    
    for i in range(0, min(50, n_windows)):
        start_sample = i * step_samples
        end_sample = start_sample + window_samples
        
        if end_sample > total_samples:
            break
        
        window_data = raw_eeg.get_data(start=start_sample, stop=end_sample)
        temp_info = raw_eeg.info.copy()
        temp_raw = mne.io.RawArray(window_data, temp_info)
        
        for band_name, (fmin, fmax) in bands.items():
            psd = temp_raw.compute_psd(method='welch', fmin=fmin, fmax=fmax, 
                                       n_fft=min(1024, window_samples), verbose=False)
            power = np.mean(psd.get_data(), axis=1)
            band_powers[band_name].append(power)
    
    # Calculate color scales for each band
    vlims = {}
    for band_name in bands.keys():
        all_powers = np.concatenate(band_powers[band_name])
        vlims[band_name] = (np.percentile(all_powers, 5), np.percentile(all_powers, 95))
    
    # Set up figure with subplots
    n_bands = len(bands)
    ncols = min(3, n_bands)
    nrows = int(np.ceil(n_bands / ncols))
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(4*ncols, 4*nrows))
    if n_bands == 1:
        axes = [axes]
    elif nrows == 1:
        axes = axes.reshape(1, -1)
    
    plt.tight_layout(rect=[0, 0, 0.95, 0.95])
    
    # Set up video writer
    output_path = Path(output_path)
    if output_path.suffix.lower() == '.gif':
        writer = PillowWriter(fps=fps)
    else:
        writer = FFMpegWriter(fps=fps, bitrate=1800)
    
    print(f"Starting multi-band video creation: {output_path}")
    
    with writer.saving(fig, str(output_path), dpi=dpi):
        for i in range(n_windows):
            start_sample = i * step_samples
            end_sample = start_sample + window_samples
            
            if end_sample > total_samples:
                break
            
            current_time = start_sample / sfreq
            
            # Extract window data
            window_data = raw_eeg.get_data(start=start_sample, stop=end_sample)
            temp_info = raw_eeg.info.copy()
            temp_raw = mne.io.RawArray(window_data, temp_info)
            
            # Plot each band
            for band_idx, (band_name, (fmin, fmax)) in enumerate(bands.items()):
                row = band_idx // ncols
                col = band_idx % ncols
                ax = axes[row, col] if nrows > 1 else axes[col]
                
                # Calculate PSD for this band
                psd = temp_raw.compute_psd(method='welch', fmin=fmin, fmax=fmax, 
                                           n_fft=min(1024, window_samples), verbose=False)
                power = np.mean(psd.get_data(), axis=1)
                
                # Clear and plot
                ax.clear()
                
                im, _ = mne.viz.plot_topomap(
                    power,
                    psd.info,
                    axes=ax,
                    vlim=vlims[band_name],
                    cmap='viridis',
                    show=False,
                    extrapolate="local",
                    contours=6,
                    outlines='head'
                )
                
                ax.set_title(f'{band_name} ({fmin}-{fmax} Hz)', fontsize=10)
            
            # Remove empty subplots
            for band_idx in range(len(bands), nrows * ncols):
                row = band_idx // ncols
                col = band_idx % ncols
                fig.delaxes(axes[row, col] if nrows > 1 else axes[col])
            
            # Add overall title
            fig.suptitle(f'Frequency Band PSD - Time: {current_time:.1f}s', fontsize=14)
            
            writer.grab_frame()
            
            if (i + 1) % 50 == 0 or i == n_windows - 1:
                progress = (i + 1) / n_windows * 100
                print(f"Progress: {progress:.1f}% ({i+1}/{n_windows} frames)")
    
    plt.close(fig)
    print(f"Multi-band video saved to: {output_path}")
    return str(output_path)


# Import your load_data functions
import pyxdf
from scipy import stats
from mne.channels import make_standard_montage

# Channel names from your load_data.py
CHANNEL_NAMES = [
    "O1", "Oz", "O2",
    "PO7", "PO3", "POz", "PO4", "PO8",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "TP9", "TP7", 
    "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
    "TP8", "TP10",
    "T7",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "T8",
    "FT7",
    "FC5", "FC3", "FC1", "FC2", "FC4", "FC6",
    "FT8", "FT10",
    "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    "AF7", "AF3", "AF4", "AF8",
    "Fp1", "Fpz", "Fp2", "MGFP"
]

def read_streams(subject_id, session_id, mode, run_id):
    """Load XDF streams for EEG, events, and eye tracking data."""
    xdf_path = f"data\\{subject_id}\\sub-{subject_id}_ses-{session_id}_task-{mode}_run-{run_id}_eeg.xdf"
    data, header = pyxdf.load_xdf(xdf_path)
    
    eeg_stream = None
    event_stream = None
    eye_stream = None
    
    for stream in data:
        if stream['info']['name'][0] == 'EyeTrackerStream':
            eye_stream = stream
        elif stream['info']['name'][0] == 'CURRYStream':
            eeg_stream = stream
        elif stream['info']['name'][0] == 'VRMarkerStream':
            event_stream = stream

    print("EEG stream head:", eeg_stream['time_series'][:5])
    print("Event stream head:", event_stream['time_series'][:5])
    print("Eye stream head:", eye_stream['time_series'][:5])
    print("Length of EEG stream:", len(eeg_stream['time_series']))
    print("Length of Event stream:", len(event_stream['time_series']))
    print("Length of Eye stream:", len(eye_stream['time_series']))
    
    return eeg_stream, event_stream, eye_stream

def create_raw_eeg(eeg_stream):
    """Create MNE Raw object from EEG stream."""
    eeg_data = np.array(eeg_stream['time_series']) / 1000 ** 2  # Scale data
    sampling_rate = float(eeg_stream['info']['nominal_srate'][0])
    info = mne.create_info(ch_names=CHANNEL_NAMES, sfreq=sampling_rate, ch_types='eeg')
    raw_eeg = mne.io.RawArray(eeg_data.T, info)  # Transpose data for MNE compatibility
    raw_eeg.set_channel_types({"MGFP": "misc"})

    # Set standard montage
    montage = make_standard_montage("standard_1020")
    raw_eeg.set_montage(montage)
    return raw_eeg

def create_events(eeg_stream, event_stream):
    """Create MNE events array from event stream."""
    # Extract event timestamps and codes
    event_timestamps = np.array(event_stream['time_stamps'])
    event_codes = np.array(event_stream['time_series']).flatten()
    
    eeg_timestamps = np.array(eeg_stream['time_stamps'])
    
    # Align events to EEG samples
    sample_numbers = np.searchsorted(eeg_timestamps, event_timestamps)
    
    # Create the events array for MNE 
    events = np.column_stack((sample_numbers, np.zeros_like(sample_numbers, dtype=int), event_codes)).astype(int)
    print("Events shape:", events.shape)
    return events

def create_psd_video_from_subject_data(subject_id, session_id, mode, run_id, 
                                       beta_band=(13, 30), window_length=1.0, overlap=0.9,
                                       output_path=None, fps=10, dpi=100,
                                       apply_basic_preprocessing=True, show_events=True):
    """
    Create PSD video directly from subject data using your load_data functions.
    
    Parameters
    ----------
    subject_id : str
        Subject identifier (e.g., 'P002')
    session_id : str
        Session identifier (e.g., 'S001')
    mode : str
        Task mode ('inner', 'performed', etc.)
    run_id : str
        Run identifier (e.g., '001')
    beta_band : tuple, optional
        Frequency range for beta band (fmin, fmax) in Hz. Default is (13, 30).
    window_length : float, optional
        Length of each time window in seconds. Default is 1.0.
    overlap : float, optional
        Overlap between consecutive windows (0-1). Default is 0.9.
    output_path : str, optional
        Path to save the output video. If None, auto-generates name.
    fps : int, optional
        Frames per second for the video. Default is 10.
    dpi : int, optional
        Resolution of the video frames. Default is 100.
    apply_basic_preprocessing : bool, optional
        Whether to apply basic filtering. Default is True.
    show_events : bool, optional
        Whether to display events in the video. Default is True.
    
    Returns
    -------
    str
        Path to the created video file
    """
    
    print(f"Loading data for {subject_id}-{session_id}-{mode}-{run_id}")
    
    # Load data using your functions
    eeg_stream, event_stream, eye_stream = read_streams(subject_id, session_id, mode, run_id)
    raw_eeg = create_raw_eeg(eeg_stream)
    events = create_events(eeg_stream, event_stream)
    
    # Apply basic preprocessing if requested
    if apply_basic_preprocessing:
        print("Applying basic preprocessing...")
        raw_eeg = raw_eeg.copy()
        raw_eeg.filter(l_freq=0.5, h_freq=100, verbose=False)  # Basic bandpass filter
        raw_eeg.notch_filter(freqs=[50], verbose=False)  # Remove power line noise
    
    # Auto-generate output path if not provided
    if output_path is None:
        output_path = f"psd_video_{subject_id}_{session_id}_{mode}_{run_id}_beta.mp4"
    
    print(f"Creating PSD video for beta band ({beta_band[0]}-{beta_band[1]} Hz)")
    if show_events:
        print(f"Found {len(events)} events to display")
    
    # Create the video with events
    video_path = create_psd_video_with_events(
        raw_eeg,
        events if show_events else None,
        beta_band=beta_band,
        window_length=window_length,
        overlap=overlap,
        output_path=output_path,
        fps=fps,
        dpi=dpi
    )
    
    return video_path

def create_multi_band_video_from_subject_data(subject_id, session_id, mode, run_id,
                                              bands=None, window_length=1.0, overlap=0.9,
                                              output_path=None, fps=10, dpi=100,
                                              apply_basic_preprocessing=True):
    """
    Create multi-band PSD video directly from subject data.
    
    Parameters
    ----------
    subject_id : str
        Subject identifier (e.g., 'P002')
    session_id : str
        Session identifier (e.g., 'S001')
    mode : str
        Task mode ('inner', 'performed', etc.)
    run_id : str
        Run identifier (e.g., '001')
    bands : dict, optional
        Dictionary with band names as keys and (fmin, fmax) tuples as values.
        Default is {'Alpha': (8, 12), 'Beta': (13, 30), 'Gamma': (30, 45)}.
    window_length : float, optional
        Length of each time window in seconds. Default is 1.0.
    overlap : float, optional
        Overlap between consecutive windows (0-1). Default is 0.9.
    output_path : str, optional
        Path to save the output video. If None, auto-generates name.
    fps : int, optional
        Frames per second for the video. Default is 10.
    dpi : int, optional
        Resolution of the video frames. Default is 100.
    apply_basic_preprocessing : bool, optional
        Whether to apply basic filtering. Default is True.
    
    Returns
    -------
    str
        Path to the created video file
    """
    
    if bands is None:
        bands = {
            'Alpha': (8, 12),
            'Beta': (13, 30), 
            'Gamma': (30, 45)
        }
    
    print(f"Loading data for {subject_id}-{session_id}-{mode}-{run_id}")
    
    # Load data using your functions
    eeg_stream, event_stream, eye_stream = read_streams(subject_id, session_id, mode, run_id)
    raw_eeg = create_raw_eeg(eeg_stream)
    events = create_events(eeg_stream, event_stream)
    
    # Apply basic preprocessing if requested
    if apply_basic_preprocessing:
        print("Applying basic preprocessing...")
        raw_eeg = raw_eeg.copy()
        raw_eeg.filter(l_freq=0.5, h_freq=100, verbose=False)
        raw_eeg.notch_filter(freqs=[50], verbose=False)
    
    # Auto-generate output path if not provided
    if output_path is None:
        band_names = "_".join(bands.keys()).lower()
        output_path = f"psd_video_{subject_id}_{session_id}_{mode}_{run_id}_{band_names}.mp4"
    
    print(f"Creating multi-band PSD video for bands: {list(bands.keys())}")
    
    # Create the video
    video_path = create_psd_video_multiple_bands(
        raw_eeg,
        bands=bands,
        window_length=window_length,
        overlap=overlap,
        output_path=output_path,
        fps=fps,
        dpi=dpi
    )
    
    return video_path

# Example usage:
if __name__ == "__main__":
    # Example: Create beta band video for a specific subject
    subject_id = "P006"
    session_id = "S001"
    mode = "inner"
    run_id = "001"
    
    try:
        # Create beta band video
        print("Creating beta band PSD video...")
        beta_video_path = create_psd_video_from_subject_data(
            subject_id=subject_id,
            session_id=session_id,
            mode=mode,
            run_id=run_id,
            beta_band=(13, 30),
            window_length=1.0,
            overlap=0.9,
            fps=10,
            apply_basic_preprocessing=True,
            show_events=True  # Enable event display
        )
        
        # Create multi-band video
        print("Creating multi-band PSD video...")
        multi_video_path = create_multi_band_video_from_subject_data(
            subject_id=subject_id,
            session_id=session_id,
            mode=mode,
            run_id=run_id,
            bands={
                'Delta': (1, 4),
                'Theta': (4, 8),
                'Alpha': (8, 12),
                'Beta': (13, 30),
                'Gamma': (30, 45)
            },
            window_length=1.0,
            overlap=0.9,
            fps=10,
            apply_basic_preprocessing=True
        )
        
        print(f"\nVideos created successfully:")
        print(f"- Beta band: {beta_video_path}")
        print(f"- Multi-band: {multi_video_path}")
        
    except Exception as e:
        print(f"Error creating videos: {str(e)}")
        print("Make sure your data files exist and the paths are correct.")