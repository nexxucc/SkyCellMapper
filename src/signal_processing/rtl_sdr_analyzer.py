#!/usr/bin/env python3
"""
Advanced RTL-SDR Signal Analysis Engine for Crowd Detection
===========================================================

This module implements sophisticated signal processing algorithms that can
detect and classify radio frequency signatures from mobile devices, providing
the foundation for crowd analysis through RF fingerprinting.

The approach combines several signal processing techniques:
1. Spectral analysis using FFT with windowing for frequency domain representation
2. Power spectral density calculation for signal strength measurement
3. Peak detection algorithms to identify signal bursts above noise floor
4. Pattern recognition to classify different types of device transmissions
5. Statistical filtering to reduce false positives from environmental noise

Author: Crowd Analysis Project
"""

import numpy as np
import scipy.signal as signal
import scipy.stats as stats
from scipy.fft import fft, fftshift, fftfreq
import rtlsdr
import time
import sqlite3
import json
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict
from threading import Lock
import warnings

# Suppress numpy warnings for cleaner output
warnings.filterwarnings('ignore', category=RuntimeWarning)

@dataclass
class SignalSignature:
    """
    Data structure representing a detected radio signal signature.
    
    This class encapsulates all the measurable characteristics of a detected
    signal that can be used for classification and device counting.
    """
    frequency_hz: float          # Center frequency of the detected signal
    power_dbm: float            # Signal power in dBm (decibels relative to 1 milliwatt)
    bandwidth_hz: float         # Estimated bandwidth of the signal
    duration_seconds: float     # How long the signal was observed
    peak_to_average_ratio: float # Ratio indicating signal burstiness
    spectral_centroid: float    # "Center of mass" of the frequency spectrum
    confidence_score: float     # How confident we are this is a real signal (0-1)
    signal_type: str           # Classified type: 'wifi', 'bluetooth', 'cellular', etc.
    timestamp: datetime        # When this signal was detected
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization"""
        data = asdict(self)
        data['timestamp'] = self.timestamp.isoformat()
        return data

class RTLSDRSignalAnalyzer:
    """
    Advanced RTL-SDR signal analyzer for crowd detection applications.
    
    This class implements sophisticated signal processing algorithms that can:
    - Detect weak signals in noisy environments
    - Classify signals by device type (mobile phones vs infrastructure)
    - Track signals over time to build device activity profiles
    - Estimate crowd density from device detection patterns
    
    The analyzer operates by scanning frequency bands sequentially, collecting
    samples, and applying multiple signal processing techniques to extract
    meaningful information about device activity in the area.
    """
    
    def __init__(self, device_index: int = 0, sample_rate: float = 2.048e6):
        """
        Initialize the RTL-SDR analyzer with optimized settings.
        
        Args:
            device_index: RTL-SDR device number (0 for first device)
            sample_rate: ADC sample rate in Hz (higher = more bandwidth, more processing)
        """
        
        # Initialize logging for detailed operation tracking
        self.logger = self._setup_logging()
        self.logger.info("Initializing RTL-SDR Signal Analyzer")
        
        # RTL-SDR device configuration
        self.device_index = device_index
        self.sample_rate = sample_rate
        self.sdr = None
        
        # Signal processing parameters (these are carefully tuned values)
        self.fft_size = 8192              # FFT window size - larger = better frequency resolution
        self.overlap_ratio = 0.5          # Overlap between consecutive FFT windows
        self.window_function = 'blackmanharris'  # Window function to reduce spectral leakage
        
        # Detection thresholds (in dBm) - these determine sensitivity
        self.noise_floor_dbm = -95        # Typical noise floor for RTL-SDR
        self.detection_thresholds = {
            'wifi_beacon': -70,           # WiFi access point beacons
            'wifi_probe': -75,            # WiFi probe requests from phones
            'bluetooth_inquiry': -80,     # Bluetooth device discovery
            'bluetooth_advertising': -75,  # Bluetooth Low Energy advertising
            'cellular_control': -85,      # Cellular control channel activity
            'cellular_traffic': -80       # Cellular voice/data traffic
        }
        
        # Signal classification parameters - these define the "fingerprints" of different device types
        self.signal_templates = {
            'wifi_beacon': {
                'bandwidth_range': (18e6, 22e6),      # 20MHz typical WiFi channel
                'power_stability': 'high',              # Beacons have consistent power
                'repetition_pattern': 'periodic',      # Sent every 100ms typically
                'frequency_bands': [(2.4e9, 2.485e9), (5.15e9, 5.85e9)]  # WiFi bands
            },
            'wifi_probe': {
                'bandwidth_range': (1e6, 20e6),       # Variable bandwidth
                'power_stability': 'medium',            # Somewhat variable power
                'repetition_pattern': 'irregular',     # Sent when scanning for networks
                'frequency_bands': [(2.4e9, 2.485e9), (5.15e9, 5.85e9)]
            },
            'bluetooth_classic': {
                'bandwidth_range': (0.8e6, 1.2e6),    # ~1MHz Bluetooth channel
                'power_stability': 'medium',            # Varies with distance/obstacles
                'repetition_pattern': 'frequency_hopping',  # Changes frequency rapidly
                'frequency_bands': [(2.402e9, 2.48e9)]
            },
            'bluetooth_le': {
                'bandwidth_range': (0.5e6, 1.5e6),    # BLE uses narrower channels
                'power_stability': 'low',               # Very low power by design
                'repetition_pattern': 'advertising',   # Periodic advertising packets
                'frequency_bands': [(2.402e9, 2.48e9)]
            },
            'cellular_gsm': {
                'bandwidth_range': (180e3, 220e3),    # 200kHz GSM channel
                'power_stability': 'high',              # Power controlled by network
                'repetition_pattern': 'tdma_bursts',   # Time division multiple access
                'frequency_bands': [(880e6, 960e6), (1710e6, 1880e6)]  # GSM bands
            },
            'cellular_lte': {
                'bandwidth_range': (1.4e6, 20e6),     # Variable LTE bandwidth
                'power_stability': 'high',              # Network power control
                'repetition_pattern': 'ofdma',         # Orthogonal frequency division
                'frequency_bands': [(700e6, 960e6), (1710e6, 2170e6), (2500e6, 2690e6)]
            }
        }
        
        # Data storage and tracking
        self.signal_history = []          # Stores detected signals over time
        self.device_tracker = {}          # Tracks individual devices across scans
        self.scan_statistics = {}         # Performance metrics and statistics
        
        # Thread safety for concurrent operations
        self.data_lock = Lock()
        
        # Initialize database for persistent storage
        self._initialize_database()
        
        self.logger.info("RTL-SDR Signal Analyzer initialized successfully")
    
    def _setup_logging(self) -> logging.Logger:
        """Set up comprehensive logging system for debugging and monitoring"""
        logger = logging.getLogger('RTLSDRAnalyzer')
        logger.setLevel(logging.INFO)
        
        # Create logs directory if it doesn't exist
        import os
        os.makedirs('../logs', exist_ok=True)
        
        # File handler for persistent logging
        file_handler = logging.FileHandler('../logs/signal_analyzer.log')
        file_handler.setLevel(logging.DEBUG)
        
        # Console handler for immediate feedback
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Detailed formatter for comprehensive information
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
        return logger
    
    def _initialize_database(self):
        """Set up SQLite database for storing signal data and analysis results"""
        try:
            import os
            os.makedirs('../data', exist_ok=True)
            
            self.db_connection = sqlite3.connect('../data/crowd_analysis.db', check_same_thread=False)
            cursor = self.db_connection.cursor()
            
            # Create table for storing individual signal detections
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS signal_detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    frequency_hz REAL NOT NULL,
                    power_dbm REAL NOT NULL,
                    bandwidth_hz REAL NOT NULL,
                    duration_seconds REAL NOT NULL,
                    peak_to_average_ratio REAL,
                    spectral_centroid REAL,
                    confidence_score REAL NOT NULL,
                    signal_type TEXT NOT NULL,
                    scan_session_id TEXT,
                    gps_latitude REAL,
                    gps_longitude REAL,
                    notes TEXT
                )
            ''')
            
            # Create table for storing crowd analysis results
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS crowd_estimates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    scan_session_id TEXT NOT NULL,
                    estimated_people INTEGER NOT NULL,
                    confidence_level REAL NOT NULL,
                    detection_method TEXT NOT NULL,
                    coverage_area_sqm REAL,
                    device_counts TEXT,  -- JSON string with device type counts
                    environmental_factors TEXT,  -- JSON string with weather, interference, etc.
                    gps_latitude REAL,
                    gps_longitude REAL,
                    notes TEXT
                )
            ''')
            
            # Create indices for faster queries
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_signal_timestamp ON signal_detections(timestamp)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_signal_frequency ON signal_detections(frequency_hz)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_crowd_timestamp ON crowd_estimates(timestamp)')
            
            self.db_connection.commit()
            self.logger.info("Database initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize database: {e}")
            raise
    
    def initialize_rtl_sdr(self) -> bool:
        """
        Initialize and configure the RTL-SDR device with optimal settings.
        
        Returns:
            bool: True if initialization successful, False otherwise
        """
        try:
            self.logger.info("Initializing RTL-SDR device")
            
            # Create RTL-SDR device object
            self.sdr = rtlsdr.RtlSdr(device_index=self.device_index)

            # Configure basic parameters with safe defaults and fallbacks to avoid large USB allocations
            # Prefer a lower sample_rate first (reduces per-read memory); fall back to configured or common values.
            try:
                # Try a conservative default first to reduce memory pressure
                self.sdr.sample_rate = 1.024e6
                self.logger.debug("Applied sample_rate = 1.024e6 for stability")
            except Exception as e1:
                self.logger.debug(f"Could not set 1.024e6 sample_rate: {e1}; falling back to configured/sample_rate")
                try:
                    self.sdr.sample_rate = float(self.sample_rate)
                    self.logger.debug(f"Applied sample_rate = {self.sdr.sample_rate}")
                except Exception as e2:
                    self.logger.warning(f"Falling back to 2.048e6: failed to set configured sample_rate: {e2}")
                    try:
                        self.sdr.sample_rate = 2.048e6
                    except Exception:
                        pass

            # Reflect the actual applied rate back into the analyzer object (useful for chunk sizing)
            try:
                self.sample_rate = float(self.sdr.sample_rate)
            except Exception:
                pass

            # Configure gain robustly (auto preferred, fallback to manual value)
            try:
                self.sdr.gain = 'auto'
                self.logger.debug("Set SDR gain = 'auto'")
            except Exception:
                try:
                    self.sdr.gain = 30
                    self.logger.debug("Set SDR gain = 30 (fallback)")
                except Exception:
                    self.logger.debug("Could not set SDR gain (leaving default)")

            
            # Test basic functionality
            test_freq = 100e6  # 100 MHz test frequency
            self.sdr.center_freq = test_freq
            time.sleep(0.5)  # Allow frequency to settle
            
            # Try to collect a small sample to verify operation
            test_samples = self.sdr.read_samples(1024)
            
            if len(test_samples) == 1024:
                self.logger.info(f"RTL-SDR initialized successfully at {self.sample_rate/1e6:.3f} MHz sample rate")
                return True
            else:
                self.logger.error("RTL-SDR initialization failed: sample collection test failed")
                return False
                
        except Exception as e:
            self.logger.error(f"RTL-SDR initialization failed: {e}")
            return False\
        
    def reopen(self) -> bool:
        """
        Close and reinitialize the underlying RtlSdr device.
        Returns True on success, False on failure.

        Use this when a USB/libusb read fails and you want a best-effort recovery.
        """
        try:
            self.logger.info("Reopening RTL-SDR device (close -> init)...")
            # Close existing device if present
            try:
                if hasattr(self, 'sdr') and self.sdr:
                    try:
                        self.sdr.close()
                        self.logger.debug("Closed existing RTL-SDR device")
                    except Exception as ce:
                        self.logger.debug(f"Error closing RTL-SDR device: {ce}")
            except Exception:
                pass

            # Small pause to allow OS USB stack to settle
            time.sleep(0.1)

            # Re-run initialize routine
            ok = self.initialize_rtl_sdr()
            if ok:
                self.logger.info("RTL-SDR device reopened successfully")
                return True
            else:
                self.logger.error("RTL-SDR device reopen failed during initialization step")
                return False
        except Exception as e:
            self.logger.error(f"Unexpected error in reopen(): {e}")
            return False

    
    def calculate_power_spectrum(self, samples: np.ndarray, center_frequency: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert time-domain IQ samples to frequency-domain power spectrum.
        
        This is one of the most critical functions in the system. It transforms
        the raw electrical measurements from the RTL-SDR into a representation
        that shows how much power is present at each frequency.
        
        Args:
            samples: Complex IQ samples from RTL-SDR
            center_frequency: The frequency the RTL-SDR was tuned to when collecting samples
            
        Returns:
            Tuple of (frequencies, power_spectrum_dbm)
        """
        
        # Apply window function to reduce spectral leakage
        # This is like putting a smooth mathematical envelope around our data
        # to prevent artificial frequency components from appearing
        if self.window_function == 'blackmanharris':
            window = signal.windows.blackmanharris(len(samples))
        elif self.window_function == 'hann':
            window = signal.windows.hann(len(samples))
        else:
            window = np.ones(len(samples))  # Rectangular window (no windowing)
        
        windowed_samples = samples * window
        
        # Calculate FFT to convert from time domain to frequency domain
        # This reveals which frequencies are present in the signal
        fft_result = fftshift(fft(windowed_samples))
        
        # Convert to power spectral density
        # Power = |amplitude|^2, and we account for the window function's effect
        power_linear = np.abs(fft_result) ** 2
        window_power = np.sum(window ** 2)  # Normalization factor for windowing
        power_linear = power_linear / (len(samples) * window_power)
        
        # Convert to dBm (decibels relative to 1 milliwatt)
        # This gives us a logarithmic scale that's easier to work with
        power_dbm = 10 * np.log10(power_linear + 1e-20) - 30  # -30 converts dBW to dBm
        
        # Create frequency axis
        frequencies = fftshift(fftfreq(len(samples), 1/self.sample_rate)) + center_frequency
        
        return frequencies, power_dbm
    
    def detect_signal_peaks(self, frequencies: np.ndarray, power_dbm: np.ndarray, 
                           threshold_dbm: float = -75) -> List[Dict]:
        """
        Detect signal peaks in the power spectrum that likely represent device transmissions.
        
        This function implements sophisticated peak detection that goes beyond simple
        thresholding to identify genuine signal peaks while rejecting noise spikes.
        
        Args:
            frequencies: Frequency array from power spectrum calculation
            power_dbm: Power spectrum in dBm
            threshold_dbm: Minimum power level to consider as a potential signal
            
        Returns:
            List of dictionaries containing detected peak information
        """
        
        detected_peaks = []
        
        # Use scipy's peak detection with multiple criteria
        # This finds peaks that stand out significantly from their surroundings
        peak_indices, peak_properties = signal.find_peaks(
            power_dbm,
            height=threshold_dbm,          # Minimum peak height
            prominence=3,                  # Peak must be at least 3dB above surroundings
            width=1,                      # Minimum width of 1 frequency bin
            distance=10                   # Peaks must be at least 10 bins apart
        )
        
        # Analyze each detected peak in detail
        for idx in peak_indices:
            peak_freq = frequencies[idx]
            peak_power = power_dbm[idx]
            
            # Calculate peak characteristics that help with classification
            
            # 1. Estimate bandwidth by finding -3dB points around the peak
            bandwidth = self._estimate_signal_bandwidth(power_dbm, idx)
            
            # 2. Calculate peak-to-average ratio (indicates signal burstiness)
            local_region = power_dbm[max(0, idx-50):min(len(power_dbm), idx+51)]
            peak_to_avg = peak_power - np.mean(local_region)
            
            # 3. Calculate spectral centroid (frequency "center of mass")
            spectral_centroid = self._calculate_spectral_centroid(frequencies, power_dbm, idx)
            
            # 4. Estimate confidence based on multiple factors
            confidence = self._calculate_peak_confidence(power_dbm, idx, peak_power, bandwidth)
            
            # Only accept peaks with reasonable confidence
            if confidence > 0.3:
                peak_info = {
                    'frequency': peak_freq,
                    'power_dbm': peak_power,
                    'bandwidth': bandwidth,
                    'peak_to_average': peak_to_avg,
                    'spectral_centroid': spectral_centroid,
                    'confidence': confidence,
                    'timestamp': datetime.now()
                }
                
                detected_peaks.append(peak_info)
        
        self.logger.debug(f"Detected {len(detected_peaks)} signal peaks above {threshold_dbm} dBm")
        return detected_peaks
    
    def _estimate_signal_bandwidth(self, power_spectrum: np.ndarray, peak_index: int) -> float:
        """
        Estimate the bandwidth of a signal by finding its -3dB points.
        
        This method finds where the signal power drops to half (-3dB) of its peak value,
        which is a standard measure of signal bandwidth.
        """
        peak_power = power_spectrum[peak_index]
        half_power_threshold = peak_power - 3.0  # -3dB point
        
        # Search left from peak for -3dB point
        left_idx = peak_index
        while left_idx > 0 and power_spectrum[left_idx] > half_power_threshold:
            left_idx -= 1
        
        # Search right from peak for -3dB point
        right_idx = peak_index
        while right_idx < len(power_spectrum) - 1 and power_spectrum[right_idx] > half_power_threshold:
            right_idx += 1
        
        # Convert index difference to bandwidth in Hz
        bandwidth_bins = right_idx - left_idx
        bandwidth_hz = bandwidth_bins * (self.sample_rate / len(power_spectrum))
        
        return bandwidth_hz
    
    def _calculate_spectral_centroid(self, frequencies: np.ndarray, power_spectrum: np.ndarray, 
                                   peak_index: int, window_size: int = 100) -> float:
        """
        Calculate the spectral centroid (frequency center of mass) around a peak.
        
        This provides information about the frequency distribution of the signal,
        which can help distinguish between different types of transmissions.
        """
        # Define analysis window around the peak
        start_idx = max(0, peak_index - window_size // 2)
        end_idx = min(len(power_spectrum), peak_index + window_size // 2)
        
        window_freqs = frequencies[start_idx:end_idx]
        window_power = power_spectrum[start_idx:end_idx]
        
        # Convert power from dB to linear scale for centroid calculation
        linear_power = 10 ** (window_power / 10)
        
        # Calculate weighted average frequency (centroid)
        if np.sum(linear_power) > 0:
            centroid = np.sum(window_freqs * linear_power) / np.sum(linear_power)
        else:
            centroid = frequencies[peak_index]  # Fallback to peak frequency
        
        return centroid
    
    def _calculate_peak_confidence(self, power_spectrum: np.ndarray, peak_index: int, 
                                 peak_power: float, bandwidth: float) -> float:
        """
        Calculate confidence score for a detected peak based on multiple criteria.
        
        This function combines several signal quality metrics to determine how
        confident we can be that a detected peak represents a real device transmission
        rather than noise or interference.
        """
        confidence_factors = []
        
        # Factor 1: Signal-to-noise ratio
        # Estimate local noise floor around the peak
        noise_window = 100
        start = max(0, peak_index - noise_window)
        end = min(len(power_spectrum), peak_index + noise_window)
        local_noise = np.percentile(power_spectrum[start:end], 20)  # 20th percentile as noise estimate
        
        snr = peak_power - local_noise
        snr_confidence = min(snr / 20.0, 1.0)  # Normalize: 20dB SNR = full confidence
        confidence_factors.append(snr_confidence)
        
        # Factor 2: Bandwidth reasonableness
        # Signals should have bandwidth within expected ranges
        if 100e3 < bandwidth < 25e6:  # 100kHz to 25MHz is reasonable for device signals
            bw_confidence = 1.0
        elif bandwidth < 50e3 or bandwidth > 50e6:  # Very narrow or very wide is suspicious
            bw_confidence = 0.2
        else:
            bw_confidence = 0.6
        confidence_factors.append(bw_confidence)
        
        # Factor 3: Peak sharpness
        # Real signals tend to have well-defined peaks
        if peak_index >= 2 and peak_index < len(power_spectrum) - 2:
            left_slope = power_spectrum[peak_index] - power_spectrum[peak_index - 2]
            right_slope = power_spectrum[peak_index] - power_spectrum[peak_index + 2]
            avg_slope = (left_slope + right_slope) / 2
            
            sharpness_confidence = min(avg_slope / 10.0, 1.0)  # 10dB slope = full confidence
            confidence_factors.append(sharpness_confidence)
        
        # Calculate overall confidence as weighted average
        overall_confidence = np.mean(confidence_factors)
        
        return max(0.0, min(1.0, overall_confidence))  # Clamp to [0, 1] range
