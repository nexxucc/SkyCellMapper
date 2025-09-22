#!/usr/bin/env python3
"""
Device Classification Engine for Crowd Analysis
==============================================

This module implements machine learning and rule-based algorithms to classify
detected radio frequency signals by device type. The classification process
determines whether signals originate from:

- Mobile phones (primary target for crowd counting)
- Infrastructure equipment (WiFi routers, cell towers - exclude from counting)
- IoT devices (various smart devices - may or may not represent people)
- Unknown devices (classify conservatively)

The classifier uses a hybrid approach combining:
1. Rule-based classification using known signal characteristics
2. Statistical pattern matching against device type signatures
3. Machine learning classification for ambiguous cases
4. Temporal pattern analysis to track device behavior over time

This multi-layered approach provides robust classification even in challenging
RF environments with interference and overlapping signals.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from typing import List, Dict, Tuple, Optional
import json
import pickle
import logging
from datetime import datetime, timedelta
from dataclasses import dataclass

@dataclass
class DeviceProfile:
    """
    Comprehensive profile of a detected device based on its RF characteristics.
    
    This structure combines multiple observations of the same device to build
    a statistical profile that improves classification accuracy over time.
    """
    device_id: str                    # Unique identifier for this device
    signal_signatures: List[Dict]     # All observed signal characteristics
    first_detection: datetime         # When device was first detected
    last_detection: datetime          # Most recent detection
    detection_count: int              # How many times we've seen this device
    frequency_preferences: List[float] # Which frequencies this device uses
    power_profile: Dict               # Statistical summary of power levels
    mobility_indicators: Dict         # Evidence of device movement
    classification: str               # Current best guess of device type
    classification_confidence: float  # How confident we are in the classification
    
class DeviceClassifier:
    """
    Advanced device classification system for crowd analysis applications.
    
    This system combines multiple classification approaches to accurately
    distinguish between different types of radio frequency emitters:
    
    1. Rule-Based Classification: Uses known technical specifications to identify
       obvious cases (e.g., WiFi beacons from access points)
       
    2. Statistical Pattern Matching: Compares observed signals against
       statistical models of different device types
       
    3. Temporal Analysis: Tracks device behavior over time to identify patterns
       characteristic of mobile vs stationary devices
       
    4. Machine Learning Classification: Uses trained models for ambiguous cases
       where rule-based approaches are insufficient
    """
    
    def __init__(self, learning_mode: bool = True):
        """
        Initialize the device classification system.
        
        Args:
            learning_mode: Whether to continuously learn from new observations
        """
        
        self.logger = logging.getLogger('DeviceClassifier')
        self.learning_mode = learning_mode
        
        # Device type definitions with detailed characteristics
        self.device_type_profiles = {
            'mobile_phone_wifi': {
                'typical_power_range': (-85, -40),     # dBm range for phone WiFi
                'bandwidth_signatures': [20e6, 40e6, 80e6, 160e6],  # WiFi channel widths
                'frequency_bands': [(2.4e9, 2.485e9), (5.15e9, 5.85e9)],
                'behavioral_patterns': {
                    'probe_requests': True,             # Phones send probe requests
                    'power_variation': 'high',          # Power varies with movement/obstacles
                    'frequency_agility': 'medium',      # May switch channels/bands
                    'duty_cycle': 'bursty'             # Transmits in bursts, not continuously
                },
                'classification_weight': 1.0,          # High importance for crowd counting
                'confidence_threshold': 0.7            # Need high confidence for phone classification
            },
            
            'mobile_phone_bluetooth': {
                'typical_power_range': (-90, -50),     # BT typically lower power than WiFi
                'bandwidth_signatures': [1e6],          # 1MHz Bluetooth channels
                'frequency_bands': [(2.402e9, 2.48e9)],
                'behavioral_patterns': {
                    'frequency_hopping': True,          # Classic Bluetooth hops frequencies
                    'power_variation': 'high',          # Varies with distance/obstacles
                    'advertising_pattern': True,        # BLE sends advertising packets
                    'duty_cycle': 'periodic'           # Regular advertising intervals
                },
                'classification_weight': 1.0,
                'confidence_threshold': 0.6
            },
            
            'mobile_phone_cellular': {
                'typical_power_range': (-100, -60),    # Cellular can be detected at longer range
                'bandwidth_signatures': [200e3, 1.4e6, 3e6, 5e6, 10e6, 15e6, 20e6],  # GSM to LTE
                'frequency_bands': [(700e6, 960e6), (1710e6, 2170e6), (2500e6, 2690e6)],
                'behavioral_patterns': {
                    'power_control': True,              # Network controls phone power
                    'handover_behavior': True,          # Phones switch between towers
                    'registration_updates': True,       # Periodic network registration
                    'duty_cycle': 'controlled'         # Network-scheduled transmissions
                },
                'classification_weight': 1.0,
                'confidence_threshold': 0.5            # Lower threshold - harder to detect
            },
            
            'wifi_access_point': {
                'typical_power_range': (-60, -20),     # APs typically higher power
                'bandwidth_signatures': [20e6, 40e6, 80e6, 160e6],
                'frequency_bands': [(2.4e9, 2.485e9), (5.15e9, 5.85e9)],
                'behavioral_patterns': {
                    'beacon_transmission': True,        # APs send regular beacons
                    'power_variation': 'low',           # Stationary, consistent power
                    'channel_stability': 'high',       # Usually stay on same channel
                    'duty_cycle': 'continuous'         # Always transmitting beacons
                },
                'classification_weight': 0.0,          # Don't count as people
                'confidence_threshold': 0.8
            },
            
            'cellular_base_station': {
                'typical_power_range': (-40, 0),       # Very high power
                'bandwidth_signatures': [5e6, 10e6, 15e6, 20e6],  # LTE carrier widths
                'frequency_bands': [(700e6, 960e6), (1710e6, 2170e6), (2500e6, 2690e6)],
                'behavioral_patterns': {
                    'broadcast_channels': True,         # Constantly broadcasting system info
                    'power_variation': 'very_low',      # Extremely stable power
                    'frequency_stability': 'very_high', # Fixed frequencies
                    'duty_cycle': 'continuous'         # Always on
                },
                'classification_weight': 0.0,          # Infrastructure, not people
                'confidence_threshold': 0.9
            },
            
            'iot_device': {
                'typical_power_range': (-95, -70),     # Usually low power
                'bandwidth_signatures': [125e3, 250e3, 500e3],  # LoRa, Zigbee, etc.
                'frequency_bands': [(433e6, 434e6), (868e6, 869e6), (2.4e9, 2.485e9)],
                'behavioral_patterns': {
                    'periodic_reports': True,           # Send data periodically
                    'power_variation': 'low',           # Usually stationary
                    'low_duty_cycle': True,            # Transmit infrequently
                    'duty_cycle': 'sparse'
                },
                'classification_weight': 0.3,          # Might represent people nearby
                'confidence_threshold': 0.7
            }
        }
        
        # Initialize machine learning components
        self.ml_classifier = None
        self.feature_scaler = StandardScaler()
        self.ml_trained = False
        
        # Device tracking database
        self.device_profiles = {}  # device_id -> DeviceProfile
        self.classification_history = []
        
        # Load pre-trained models if available
        self._load_trained_models()
        
        self.logger.info("Device Classifier initialized")
    
    def classify_signal(self, signal_signature: Dict) -> Tuple[str, float]:
        """
        Classify a detected signal signature to determine device type.
        
        This is the main entry point for classification. It applies multiple
        classification methods in sequence, using the most confident result.
        
        Args:
            signal_signature: Dictionary containing signal characteristics
            
        Returns:
            Tuple of (device_type, confidence_score)
        """
        
        # Extract key features for classification
        frequency = signal_signature.get('frequency', 0)
        power_dbm = signal_signature.get('power_dbm', -999)
        bandwidth = signal_signature.get('bandwidth', 0)
        peak_to_avg = signal_signature.get('peak_to_average', 0)
        spectral_centroid = signal_signature.get('spectral_centroid', frequency)
        
        # Apply multiple classification methods
        classification_results = []
        
        # Method 1: Rule-based classification
        rule_type, rule_confidence = self._rule_based_classification(
            frequency, power_dbm, bandwidth, peak_to_avg
        )
        if rule_confidence > 0.7:  # High confidence rule-based result
            classification_results.append((rule_type, rule_confidence, 'rule_based'))
        
        # Method 2: Statistical pattern matching
        pattern_type, pattern_confidence = self._pattern_matching_classification(
            frequency, power_dbm, bandwidth, peak_to_avg, spectral_centroid
        )
        classification_results.append((pattern_type, pattern_confidence, 'pattern_matching'))
        
        # Method 3: Machine learning classification (if trained model available)
        if self.ml_trained:
            ml_type, ml_confidence = self._ml_classification(signal_signature)
            classification_results.append((ml_type, ml_confidence, 'machine_learning'))
        
        # Select best classification result
        if classification_results:
            # Sort by confidence and select highest
            best_result = max(classification_results, key=lambda x: x[1])
            final_type, final_confidence, method = best_result
            
            self.logger.debug(f"Classified signal at {frequency/1e6:.1f}MHz as {final_type} "
                            f"(confidence: {final_confidence:.3f}, method: {method})")
            
            return final_type, final_confidence
        else:
            return 'unknown', 0.0
    
    def _rule_based_classification(self, frequency: float, power_dbm: float, 
                                 bandwidth: float, peak_to_avg: float) -> Tuple[str, float]:
        """
        Apply rule-based classification using known device characteristics.
        
        This method uses hard-coded rules based on technical specifications
        and typical behavior of different device types. It's most reliable
        for clear-cut cases like infrastructure equipment.
        """
        
        # Rule 1: Very high power + continuous operation = Base station
        if power_dbm > -40 and peak_to_avg < 2:
            for band_start, band_end in [(700e6, 960e6), (1710e6, 2170e6)]:
                if band_start <= frequency <= band_end:
                    return 'cellular_base_station', 0.95
        
        # Rule 2: WiFi beacon characteristics
        if 2.4e9 <= frequency <= 2.485e9 or 5.15e9 <= frequency <= 5.85e9:
            # Strong, stable signal with WiFi bandwidth = likely access point
            if (-60 <= power_dbm <= -20 and 
                18e6 <= bandwidth <= 25e6 and 
                peak_to_avg < 3):
                return 'wifi_access_point', 0.90
            
            # Moderate power with high variability = likely mobile device
            elif (-85 <= power_dbm <= -40 and peak_to_avg > 5):
                return 'mobile_phone_wifi', 0.75
        
        # Rule 3: Bluetooth frequency hopping patterns
        if 2.402e9 <= frequency <= 2.48e9 and 0.8e6 <= bandwidth <= 1.2e6:
            if peak_to_avg > 8:  # Bursty transmission typical of mobile devices
                return 'mobile_phone_bluetooth', 0.70
        
        # Rule 4: Cellular control channels
        for band_start, band_end in [(880e6, 960e6), (1710e6, 1880e6)]:
            if (band_start <= frequency <= band_end and 
                180e3 <= bandwidth <= 220e3):  # GSM channel width
                if -100 <= power_dbm <= -60:
                    return 'mobile_phone_cellular', 0.60
        
        # Rule 5: IoT device signatures
        iot_bands = [(433e6, 434e6), (868e6, 869e6), (915e6, 928e6)]
        for band_start, band_end in iot_bands:
            if (band_start <= frequency <= band_end and 
                power_dbm < -70 and 
                bandwidth < 1e6):
                return 'iot_device', 0.65
        
        return 'unknown', 0.0
    
    def _pattern_matching_classification(self, frequency: float, power_dbm: float,
                                       bandwidth: float, peak_to_avg: float,
                                       spectral_centroid: float) -> Tuple[str, float]:
        """
        Classify signals using statistical pattern matching against device profiles.
        
        This method calculates similarity scores between the observed signal
        and the statistical patterns typical of each device type.
        """
        
        best_match = 'unknown'
        best_score = 0.0
        
        for device_type, profile in self.device_type_profiles.items():
            similarity_score = 0.0
            score_components = 0
            
            # Check frequency band matching
            frequency_match = False
            for band_start, band_end in profile['frequency_bands']:
                if band_start <= frequency <= band_end:
                    frequency_match = True
                    similarity_score += 0.3
                    break
            
            if not frequency_match:
                continue  # Skip if frequency doesn't match any expected bands
            
            score_components += 1
            
            # Check power range matching
            power_min, power_max = profile['typical_power_range']
            if power_min <= power_dbm <= power_max:
                # Power is within expected range
                power_score = 0.25
            else:
                # Calculate penalty for being outside range
                if power_dbm < power_min:
                    power_score = max(0, 0.25 - (power_min - power_dbm) * 0.01)
                else:
                    power_score = max(0, 0.25 - (power_dbm - power_max) * 0.01)
            
            similarity_score += power_score
            score_components += 1
            
            # Check bandwidth matching
            bandwidth_match_score = 0
            for expected_bw in profile['bandwidth_signatures']:
                bw_error = abs(bandwidth - expected_bw) / expected_bw
                if bw_error < 0.2:  # Within 20% of expected bandwidth
                    bandwidth_match_score = max(bandwidth_match_score, 0.25 * (1 - bw_error * 5))
            
            similarity_score += bandwidth_match_score
            score_components += 1
            
            # Check behavioral pattern indicators
            behavioral_score = 0
            if 'power_variation' in profile['behavioral_patterns']:
                expected_variation = profile['behavioral_patterns']['power_variation']
                if expected_variation == 'high' and peak_to_avg > 5:
                    behavioral_score += 0.1
                elif expected_variation == 'low' and peak_to_avg < 3:
                    behavioral_score += 0.1
                elif expected_variation == 'very_low' and peak_to_avg < 1:
                    behavioral_score += 0.15
            
            similarity_score += behavioral_score
            score_components += 1
            
            # Normalize score
            if score_components > 0:
                normalized_score = similarity_score / score_components
                
                # Apply confidence threshold
                if normalized_score >= profile['confidence_threshold']:
                    if normalized_score > best_score:
                        best_score = normalized_score
                        best_match = device_type
        
        return best_match, best_score
    
    def _ml_classification(self, signal_signature: Dict) -> Tuple[str, float]:
        """
        Apply machine learning classification for ambiguous cases.
        
        This method uses a trained Random Forest classifier to handle cases
        where rule-based and pattern matching approaches are uncertain.
        """
        
        if not self.ml_trained or self.ml_classifier is None:
            return 'unknown', 0.0
        
        try:
            # Extract features for ML model
            features = self._extract_ml_features(signal_signature)
            features_scaled = self.feature_scaler.transform([features])
            
            # Get classification probabilities
            probabilities = self.ml_classifier.predict_proba(features_scaled)[0]
            class_labels = self.ml_classifier.classes_
            
            # Find best classification
            best_idx = np.argmax(probabilities)
            best_class = class_labels[best_idx]
            best_confidence = probabilities[best_idx]
            
            return best_class, best_confidence
            
        except Exception as e:
            self.logger.error(f"ML classification failed: {e}")
            return 'unknown', 0.0
    
    def _extract_ml_features(self, signal_signature: Dict) -> List[float]:
        """
        Extract numerical features from signal signature for machine learning.
        
        This converts the signal characteristics into a standardized feature
        vector that can be used by machine learning algorithms.
        """
        
        frequency = signal_signature.get('frequency', 0)
        power_dbm = signal_signature.get('power_dbm', -999)
        bandwidth = signal_signature.get('bandwidth', 0)
        peak_to_avg = signal_signature.get('peak_to_average', 0)
        spectral_centroid = signal_signature.get('spectral_centroid', frequency)
        confidence = signal_signature.get('confidence', 0)
        
        features = [
            frequency / 1e9,                    # Normalize to GHz
            power_dbm + 100,                    # Shift to positive range
            np.log10(bandwidth + 1),            # Log scale for bandwidth
            peak_to_avg,                        # Peak-to-average ratio
            abs(spectral_centroid - frequency) / 1e6,  # Spectral centroid offset
            confidence,                         # Original confidence score
            
            # Binary frequency band indicators
            1.0 if 2.4e9 <= frequency <= 2.485e9 else 0.0,    # 2.4GHz WiFi
            1.0 if 5.15e9 <= frequency <= 5.85e9 else 0.0,    # 5GHz WiFi
            1.0 if 2.402e9 <= frequency <= 2.48e9 else 0.0,   # Bluetooth
            1.0 if 700e6 <= frequency <= 960e6 else 0.0,      # Low cellular
            1.0 if 1710e6 <= frequency <= 2170e6 else 0.0,    # High cellular
        ]
        
        return features
    
    def update_device_profile(self, device_id: str, signal_signature: Dict, 
                            classification: str, confidence: float):
        """
        Update or create device profile based on new observation.
        
        This function maintains long-term profiles of detected devices,
        which improves classification accuracy over time through learning.
        """
        
        current_time = datetime.now()
        
        if device_id not in self.device_profiles:
            # Create new device profile
            self.device_profiles[device_id] = DeviceProfile(
                device_id=device_id,
                signal_signatures=[signal_signature],
                first_detection=current_time,
                last_detection=current_time,
                detection_count=1,
                frequency_preferences=[signal_signature.get('frequency', 0)],
                power_profile={'powers': [signal_signature.get('power_dbm', -999)]},
                mobility_indicators={},
                classification=classification,
                classification_confidence=confidence
            )
        else:
            # Update existing profile
            profile = self.device_profiles[device_id]
            profile.signal_signatures.append(signal_signature)
            profile.last_detection = current_time
            profile.detection_count += 1
            profile.frequency_preferences.append(signal_signature.get('frequency', 0))
            profile.power_profile['powers'].append(signal_signature.get('power_dbm', -999))
            
            # Update classification if new confidence is higher
            if confidence > profile.classification_confidence:
                profile.classification = classification
                profile.classification_confidence = confidence
            
            # Analyze mobility indicators
            self._analyze_device_mobility(profile)
        
        self.logger.debug(f"Updated profile for device {device_id}: {classification} "
                         f"(confidence: {confidence:.3f})")
    
    def _analyze_device_mobility(self, profile: DeviceProfile):
        """
        Analyze device mobility patterns from signal history.
        
        Mobile devices show different patterns than stationary infrastructure:
        - Power level variations (movement relative to receiver)
        - Frequency changes (switching networks/channels)
        - Temporal patterns (on/off cycles typical of mobile use)
        """
        
        if len(profile.power_profile['powers']) < 5:
            return  # Need more data for mobility analysis
        
        powers = np.array(profile.power_profile['powers'][-20:])  # Last 20 observations
        frequencies = np.array(profile.frequency_preferences[-20:])
        
        # Calculate power variation (indicator of mobility)
        power_std = np.std(powers)
        power_range = np.max(powers) - np.min(powers)
        
        # Calculate frequency diversity (indicator of network switching)
        unique_frequencies = len(np.unique(frequencies))
        frequency_changes = np.sum(np.diff(frequencies) != 0)
        
        # Update mobility indicators
        profile.mobility_indicators.update({
            'power_variation_std': power_std,
            'power_range_db': power_range,
            'frequency_diversity': unique_frequencies,
            'frequency_change_rate': frequency_changes / len(frequencies),
            'last_analysis': datetime.now()
        })
        
        # Adjust classification based on mobility
        if (power_std > 5 and unique_frequencies > 2):  # High mobility indicators
            if 'access_point' in profile.classification:
                # Reclassify as mobile device if showing mobility
                profile.classification = profile.classification.replace('access_point', 'mobile_phone')
                profile.classification_confidence = min(profile.classification_confidence, 0.8)
    
    def get_device_statistics(self) -> Dict:
        """
        Generate comprehensive statistics about detected devices.
        
        Returns:
            Dictionary containing device counts, classifications, and confidence metrics
        """
        
        stats = {
            'total_devices': len(self.device_profiles),
            'device_type_counts': {},
            'confidence_distribution': {},
            'temporal_analysis': {}
        }
        
        # Count devices by type
        for profile in self.device_profiles.values():
            device_type = profile.classification
            stats['device_type_counts'][device_type] = stats['device_type_counts'].get(device_type, 0) + 1
        
        # Analyze confidence distribution
        confidences = [p.classification_confidence for p in self.device_profiles.values()]
        if confidences:
            stats['confidence_distribution'] = {
                'mean': np.mean(confidences),
                'std': np.std(confidences),
                'high_confidence_count': sum(1 for c in confidences if c > 0.8),
                'low_confidence_count': sum(1 for c in confidences if c < 0.5)
            }
        
        # Temporal analysis
        current_time = datetime.now()
        recent_threshold = current_time - timedelta(minutes=10)
        
        recent_devices = [p for p in self.device_profiles.values() 
                         if p.last_detection > recent_threshold]
        
        stats['temporal_analysis'] = {
            'active_devices_last_10min': len(recent_devices),
            'mobile_devices_active': len([p for p in recent_devices 
                                        if 'mobile_phone' in p.classification]),
            'infrastructure_devices': len([p for p in recent_devices 
                                         if p.classification in ['wifi_access_point', 'cellular_base_station']])
        }
        
        return stats
    
    def _load_trained_models(self):
        """Load pre-trained machine learning models if available."""
        try:
            import os
            model_path = '../data/ml_classifier.pkl'
            scaler_path = '../data/feature_scaler.pkl'
            
            if os.path.exists(model_path) and os.path.exists(scaler_path):
                with open(model_path, 'rb') as f:
                    self.ml_classifier = pickle.load(f)
                with open(scaler_path, 'rb') as f:
                    self.feature_scaler = pickle.load(f)
                
                self.ml_trained = True
                self.logger.info("Loaded pre-trained ML models")
            else:
                self.logger.info("No pre-trained models found, using rule-based classification only")
        
        except Exception as e:
            self.logger.warning(f"Failed to load pre-trained models: {e}")