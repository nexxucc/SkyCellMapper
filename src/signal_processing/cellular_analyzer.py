#!/usr/bin/env python3
"""
Cellular Band Analyzer for RTL-SDR (24-1766 MHz)
================================================

This module focuses specifically on detecting and analyzing cellular
signals within the RTL-SDR's frequency range. It implements sophisticated
algorithms to detect mobile phone activity through cellular network
communications.

Key Focus Areas:
- GSM 850 band (824-894 MHz) - US cellular
- GSM 900 band (880-960 MHz) - International cellular  
- DCS 1800 band (1710-1766 MHz) - Partial coverage
- ISM bands (433, 868, 915 MHz) - IoT and activity indicators

This approach leverages the fact that mobile phones continuously
communicate with cellular towers, providing a reliable indicator
of human presence even when WiFi and Bluetooth are not detectable.
"""

import numpy as np
import scipy.signal as signal
from scipy.fft import fft, fftshift, fftfreq
import rtlsdr
import time
import logging
from datetime import datetime
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

@dataclass
class CellularSignature:
    """
    Data structure representing detected cellular activity.
    
    Cellular signals have unique characteristics that distinguish them
    from other RF sources: they use specific time slots, power control,
    and have predictable protocol patterns.
    """
    frequency_hz: float          # Exact frequency of detected activity
    signal_strength_dbm: float   # Power level in dBm
    bandwidth_estimate: float    # Estimated channel bandwidth
    activity_pattern: str        # Type of cellular activity detected
    confidence_score: float      # How certain we are this is cellular (0-1)
    timestamp: datetime         # When the activity was observed
    estimated_devices: int      # Estimated number of phones causing this activity

class CellularBandAnalyzer:
    """
    Specialized analyzer for detecting crowd activity through cellular signals.
    
    This class implements algorithms specifically designed to detect mobile
    phone activity by monitoring cellular frequency bands. Unlike trying to
    detect individual phone transmissions (which is very difficult), this
    approach looks for patterns of cellular network activity that correlate
    with the number of phones in an area.
    
    The key insight is that cellular towers adjust their activity patterns
    based on the number of phones they're serving. More phones = more
    control channel activity, more frequent updates, and different traffic
    patterns.
    """
    
    def __init__(self, rtl_sdr_device: rtlsdr.RtlSdr):
        """
        Initialize the cellular analyzer with an RTL-SDR device.
        
        Args:
            rtl_sdr_device: Configured RTL-SDR device object
        """
        
        self.sdr = rtl_sdr_device
        self.logger = logging.getLogger('CellularAnalyzer')
        
        # Define the cellular frequency bands we can actually monitor
        # These are tailored to your RTL-SDR's 24-1766 MHz range
        self.cellular_bands = {
            'gsm_850_uplink': {
                'frequency_range': (824e6, 849e6),    # Phones transmitting to tower
                'channel_spacing': 200e3,              # 200 kHz per channel
                'scan_priority': 'high',               # High priority for detection
                'expected_activity': 'phone_transmissions',
                'detection_method': 'burst_detection'
            },
            
            'gsm_850_downlink': {
                'frequency_range': (869e6, 894e6),    # Tower transmitting to phones
                'channel_spacing': 200e3,
                'scan_priority': 'high', 
                'expected_activity': 'tower_broadcasts',
                'detection_method': 'continuous_monitoring'
            },
            
            'gsm_900_uplink': {
                'frequency_range': (880e6, 915e6),    # International GSM uplink
                'channel_spacing': 200e3,
                'scan_priority': 'very_high',          # Most common internationally
                'expected_activity': 'phone_transmissions', 
                'detection_method': 'burst_detection'
            },
            
            'gsm_900_downlink': {
                'frequency_range': (925e6, 960e6),    # International GSM downlink
                'channel_spacing': 200e3,
                'scan_priority': 'very_high',
                'expected_activity': 'tower_broadcasts',
                'detection_method': 'continuous_monitoring'  
            },
            
            'dcs_1800_partial': {
                'frequency_range': (1710e6, 1766e6),  # Partial DCS coverage
                'channel_spacing': 200e3,
                'scan_priority': 'medium',             # At edge of RTL-SDR range
                'expected_activity': 'tower_broadcasts',
                'detection_method': 'power_monitoring'
            }
        }
        
        # ISM bands for additional activity indicators
        self.ism_bands = {
            'ism_433': {
                'center_frequency': 433.92e6,
                'bandwidth': 1e6,
                'activity_type': 'iot_devices_car_remotes',
                'crowd_correlation': 'medium'
            },
            
            'ism_868': {
                'center_frequency': 868e6, 
                'bandwidth': 2e6,
                'activity_type': 'smart_home_sensors',
                'crowd_correlation': 'medium'
            },
            
            'ism_915': {
                'center_frequency': 915e6,
                'bandwidth': 2e6, 
                'activity_type': 'industrial_iot_systems',
                'crowd_correlation': 'low_to_medium'
            }
        }
        
        # Detection parameters optimized for cellular signals
        self.detection_params = {
            'fft_size': 16384,                    # Large FFT for frequency resolution
            'integration_time': 10.0,             # Seconds to observe each band
            'noise_floor_percentile': 20,         # Use 20th percentile as noise floor
            'cellular_detection_threshold': 8,    # dB above noise floor
            'burst_detection_sensitivity': 5      # dB for burst detection
        }
        
        # Historical data for pattern recognition
        self.activity_history = {}
        self.baseline_established = False
        
        self.logger.info("Cellular Band Analyzer initialized for RTL-SDR range 24-1766 MHz")
    
    def establish_baseline(self, duration_minutes: int = 5) -> Dict:
        """
        Establish baseline cellular activity levels when no crowd is present.
        
        This is crucial for crowd analysis because cellular networks have
        background activity even with no phones present. By measuring this
        baseline, we can identify increases in activity that indicate crowds.
        
        Args:
            duration_minutes: How long to monitor for baseline establishment
            
        Returns:
            Dictionary containing baseline measurements for each band
        """
        
        self.logger.info(f"🔧 Establishing cellular baseline over {duration_minutes} minutes...")
        
        baseline_data = {}
        
        # Monitor each cellular band to establish normal activity levels
        for band_name, band_config in self.cellular_bands.items():
            self.logger.info(f"   📡 Measuring {band_name} baseline...")
            
            # Calculate center frequency for this band
            freq_start, freq_end = band_config['frequency_range']
            center_freq = (freq_start + freq_end) / 2
            
            # Set RTL-SDR to this frequency
            self.sdr.center_freq = center_freq
            time.sleep(1.0)  # Allow frequency to settle
            
            # Collect baseline measurements
            baseline_measurements = []
            measurement_duration = 30  # 30 seconds per measurement
            num_measurements = (duration_minutes * 60) // measurement_duration
            
            for measurement in range(num_measurements):
                # Collect samples
                samples = self.sdr.read_samples(int(self.sdr.sample_rate * measurement_duration))
                
                # Calculate power spectrum
                frequencies, power_spectrum = self._calculate_power_spectrum(samples, center_freq)
                
                # Measure overall activity level in this band
                band_mask = (frequencies >= freq_start) & (frequencies <= freq_end)
                band_power = power_spectrum[band_mask]
                
                if len(band_power) > 0:
                    # Statistical measures of activity
                    activity_metrics = {
                        'mean_power': np.mean(band_power),
                        'max_power': np.max(band_power),
                        'power_variance': np.var(band_power),
                        'activity_peaks': len(signal.find_peaks(band_power, height=np.mean(band_power) + 5)[0])
                    }
                    
                    baseline_measurements.append(activity_metrics)
                
                # Show progress
                if measurement % 2 == 0:  # Every minute
                    progress = (measurement + 1) / num_measurements * 100
                    print(f"     Progress: {progress:.0f}% complete")
            
            # Calculate baseline statistics
            if baseline_measurements:
                baseline_data[band_name] = {
                    'mean_power': np.mean([m['mean_power'] for m in baseline_measurements]),
                    'power_std': np.std([m['mean_power'] for m in baseline_measurements]),
                    'typical_peaks': np.mean([m['activity_peaks'] for m in baseline_measurements]),
                    'peak_std': np.std([m['activity_peaks'] for m in baseline_measurements]),
                    'sample_count': len(baseline_measurements)
                }
                
                self.logger.info(f"   ✅ {band_name}: Mean power {baseline_data[band_name]['mean_power']:.1f} dBm, "
                               f"Typical peaks: {baseline_data[band_name]['typical_peaks']:.1f}")
        
        # Store baseline for future comparisons
        self.baseline_data = baseline_data
        self.baseline_established = True
        
        self.logger.info("✅ Cellular baseline established successfully")
        return baseline_data
    
    def detect_cellular_crowd_activity(self, scan_duration: int = 30) -> Dict:
        """
        Detect crowd-related cellular activity by comparing current activity to baseline.
        
        This method looks for increases in cellular network activity that typically
        occur when more phones are present in an area. The approach is based on the
        principle that cellular networks become more active when serving more devices.
        
        Args:
            scan_duration: How long to scan for activity (seconds)
            
        Returns:
            Dictionary containing crowd activity analysis
        """
        
        if not self.baseline_established:
            self.logger.warning("⚠️ Baseline not established. Results may be unreliable.")
        
        self.logger.info(f"🔍 Scanning for cellular crowd activity ({scan_duration}s)...")
        
        current_activity = {}
        crowd_indicators = {}
        
        # Scan each cellular band for current activity
        for band_name, band_config in self.cellular_bands.items():
            freq_start, freq_end = band_config['frequency_range']
            center_freq = (freq_start + freq_end) / 2
            
            self.logger.info(f"   📡 Scanning {band_name} ({center_freq/1e6:.1f} MHz)")
            
            # Set frequency and scan
            self.sdr.center_freq = center_freq
            time.sleep(0.5)
            
            # Collect extended samples for better analysis
            samples = self.sdr.read_samples(int(self.sdr.sample_rate * scan_duration))
            frequencies, power_spectrum = self._calculate_power_spectrum(samples, center_freq)
            
            # Focus analysis on the specific cellular band
            band_mask = (frequencies >= freq_start) & (frequencies <= freq_end)
            band_power = power_spectrum[band_mask]
            band_frequencies = frequencies[band_mask]
            
            if len(band_power) > 0:
                # Analyze current activity patterns
                current_metrics = self._analyze_cellular_patterns(
                    band_frequencies, band_power, band_config
                )
                
                current_activity[band_name] = current_metrics
                
                # Compare to baseline if available
                if self.baseline_established and band_name in self.baseline_data:
                    baseline = self.baseline_data[band_name]
                    
                    # Calculate activity increases
                    power_increase = current_metrics['mean_power'] - baseline['mean_power']
                    peaks_increase = current_metrics['activity_peaks'] - baseline['typical_peaks']
                    
                    # Normalize by baseline variability
                    power_significance = power_increase / max(baseline['power_std'], 1.0)
                    peaks_significance = peaks_increase / max(baseline['peak_std'], 1.0)
                    
                    # Crowd activity indicators
                    crowd_indicators[band_name] = {
                        'power_increase_db': power_increase,
                        'power_significance': power_significance,
                        'peaks_increase': peaks_increase,
                        'peaks_significance': peaks_significance,
                        'overall_activity_score': (power_significance + peaks_significance) / 2
                    }
                    
                    self.logger.info(f"     Activity score: {crowd_indicators[band_name]['overall_activity_score']:.2f}")
                else:
                    # No baseline comparison available
                    crowd_indicators[band_name] = {
                        'raw_activity_level': current_metrics['mean_power'],
                        'peak_activity': current_metrics['activity_peaks'],
                        'note': 'no_baseline_comparison'
                    }
        
        # Aggregate results across all bands
        overall_assessment = self._assess_overall_crowd_activity(crowd_indicators)
        
        results = {
            'timestamp': datetime.now(),
            'scan_duration': scan_duration,
            'band_activity': current_activity,
            'crowd_indicators': crowd_indicators,
            'overall_assessment': overall_assessment
        }
        
        self.logger.info(f"📊 Overall crowd activity assessment: {overall_assessment['estimated_crowd_level']}")
        
        return results
    
    def _calculate_power_spectrum(self, samples: np.ndarray, center_frequency: float) -> Tuple[np.ndarray, np.ndarray]:
        """Calculate power spectrum optimized for cellular signal detection"""
        
        # Apply Blackman-Harris window for excellent spectral resolution
        window = signal.windows.blackmanharris(len(samples))
        windowed_samples = samples * window
        
        # Calculate FFT with high resolution
        fft_result = fftshift(fft(windowed_samples, n=self.detection_params['fft_size']))
        
        # Convert to power in dBm
        power_linear = np.abs(fft_result) ** 2
        power_dbm = 10 * np.log10(power_linear + 1e-20) - 30
        
        # Generate frequency axis
        frequencies = fftshift(fftfreq(self.detection_params['fft_size'], 
                                      1/self.sdr.sample_rate)) + center_frequency
        
        return frequencies, power_dbm
    
    def _analyze_cellular_patterns(self, frequencies: np.ndarray, power_spectrum: np.ndarray, 
                                 band_config: Dict) -> Dict:
        """
        Analyze power spectrum for cellular-specific activity patterns.
        
        This method looks for characteristics typical of cellular communications:
        - Regular channel spacing (200 kHz for GSM)
        - Burst patterns typical of cellular protocols
        - Power distribution patterns
        """
        
        # Basic power statistics
        mean_power = np.mean(power_spectrum)
        max_power = np.max(power_spectrum)
        power_variance = np.var(power_spectrum)
        
        # Detect activity peaks (potential channels with traffic)
        noise_floor = np.percentile(power_spectrum, self.detection_params['noise_floor_percentile'])
        threshold = noise_floor + self.detection_params['cellular_detection_threshold']
        
        peaks, peak_properties = signal.find_peaks(
            power_spectrum,
            height=threshold,
            distance=int(band_config['channel_spacing'] / (frequencies[1] - frequencies[0]))
        )
        
        # Analyze peak characteristics
        if len(peaks) > 0:
            peak_powers = power_spectrum[peaks]
            peak_frequencies = frequencies[peaks]
            
            # Look for regular spacing (characteristic of cellular channels)
            if len(peaks) > 1:
                frequency_spacings = np.diff(peak_frequencies)
                regular_spacing_score = self._assess_channel_regularity(
                    frequency_spacings, band_config['channel_spacing']
                )
            else:
                regular_spacing_score = 0.0
            
            # Estimate number of active channels
            active_channels = len([p for p in peak_powers if p > threshold + 3])
        else:
            regular_spacing_score = 0.0
            active_channels = 0
        
        analysis_result = {
            'mean_power': mean_power,
            'max_power': max_power, 
            'power_variance': power_variance,
            'noise_floor': noise_floor,
            'activity_peaks': len(peaks),
            'active_channels': active_channels,
            'regular_spacing_score': regular_spacing_score,
            'signal_to_noise_ratio': max_power - noise_floor
        }
        
        return analysis_result
    
    def _assess_channel_regularity(self, spacings: np.ndarray, expected_spacing: float) -> float:
        """
        Assess how regular the detected peak spacings are compared to expected cellular channel spacing.
        
        Cellular networks use very regular channel spacing, so detecting this regularity
        is a strong indicator that we're seeing actual cellular activity rather than noise.
        """
        
        if len(spacings) == 0:
            return 0.0
        
        # Calculate how close the spacings are to the expected cellular channel spacing
        relative_errors = np.abs(spacings - expected_spacing) / expected_spacing
        
        # Score based on how many spacings are within 10% of expected
        tolerance = 0.1  # 10% tolerance
        good_spacings = np.sum(relative_errors < tolerance)
        regularity_score = good_spacings / len(spacings)
        
        return regularity_score
    
    def _assess_overall_crowd_activity(self, crowd_indicators: Dict) -> Dict:
        """
        Combine activity indicators from all cellular bands to assess overall crowd level.
        
        This method implements a fusion algorithm that combines evidence from multiple
        cellular bands to produce a single crowd activity assessment.
        """
        
        if not crowd_indicators:
            return {
                'estimated_crowd_level': 'unknown',
                'confidence': 0.0,
                'estimated_devices': 0
            }
        
        # Collect activity scores from bands that have baseline comparison
        activity_scores = []
        band_weights = {
            'gsm_900_uplink': 1.0,    # Highest weight - most reliable
            'gsm_900_downlink': 0.8,  # Good reliability
            'gsm_850_uplink': 0.9,    # High reliability
            'gsm_850_downlink': 0.7,  # Moderate reliability
            'dcs_1800_partial': 0.5   # Lower weight - at edge of range
        }
        
        weighted_scores = []
        
        for band_name, indicators in crowd_indicators.items():
            if 'overall_activity_score' in indicators:
                weight = band_weights.get(band_name, 0.5)
                weighted_scores.append(indicators['overall_activity_score'] * weight)
        
        if weighted_scores:
            overall_score = np.mean(weighted_scores)
            
            # Convert score to crowd level categories
            if overall_score > 2.0:
                crowd_level = 'high'
                estimated_devices = int(15 + overall_score * 5)  # Rough estimate
            elif overall_score > 1.0:
                crowd_level = 'medium'
                estimated_devices = int(5 + overall_score * 8)
            elif overall_score > 0.5:
                crowd_level = 'low'
                estimated_devices = int(1 + overall_score * 6)
            else:
                crowd_level = 'minimal'
                estimated_devices = 0
            
            # Confidence based on consistency across bands
            confidence = min(0.9, len(weighted_scores) / len(self.cellular_bands) * 
                           (1.0 - np.std(weighted_scores) / max(np.mean(weighted_scores), 0.1)))
        else:
            crowd_level = 'unknown'
            estimated_devices = 0
            confidence = 0.0
        
        return {
            'estimated_crowd_level': crowd_level,
            'confidence': confidence,
            'estimated_devices': estimated_devices,
            'activity_score': overall_score if weighted_scores else 0.0
        }
