#!/usr/bin/env python3
"""
Advanced Crowd Estimation Engine
===============================

This module implements sophisticated algorithms to convert device detection
data into realistic crowd size estimates. The estimation process accounts for:

1. Device Penetration Rates: Not everyone carries detectable devices
2. Multiple Device Ownership: Some people carry multiple devices
3. Temporal Patterns: People arrive and leave, devices turn on/off
4. Spatial Distribution: Device detection range varies by technology
5. Environmental Factors: Weather, interference, obstacles affect detection
6. Statistical Uncertainty: All estimates include confidence intervals

The system uses a multi-model approach combining:
- Bayesian inference for uncertainty quantification
- Time-series analysis for temporal patterns
- Spatial modeling for coverage area estimation
- Monte Carlo simulation for confidence intervals
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List, Tuple, Optional
import json
import logging
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
import sqlite3
from collections import defaultdict

@dataclass
class CrowdEstimate:
    """
    Comprehensive crowd size estimate with uncertainty quantification.
    """
    timestamp: datetime
    estimated_people: int              # Best estimate of crowd size
    confidence_interval_low: int       # Lower bound (95% confidence)
    confidence_interval_high: int      # Upper bound (95% confidence)
    confidence_score: float           # Overall confidence in estimate (0-1)
    contributing_factors: Dict        # Breakdown of estimation factors
    detection_summary: Dict           # Summary of device detections
    environmental_conditions: Dict    # Factors affecting detection
    spatial_coverage: Dict           # Area coverage information
    estimation_method: str           # Which estimation method was used
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization"""
        data = asdict(self)
        data['timestamp'] = self.timestamp.isoformat()
        return data

class CrowdEstimator:
    """
    Advanced crowd estimation system using multiple statistical models.
    
    This system combines several estimation approaches to provide robust
    crowd size estimates even in challenging conditions:
    
    1. Device-Based Estimation: Uses detected device counts with penetration corrections
    2. Temporal Modeling: Accounts for time-based patterns in device visibility
    3. Spatial Modeling: Considers detection range and coverage area
    4. Bayesian Inference: Combines multiple information sources with uncertainty
    5. Ensemble Methods: Averages multiple estimation approaches
    """
    
    def __init__(self, db_connection: sqlite3.Connection):
        """
        Initialize the crowd estimation system.
        
        Args:
            db_connection: Database connection for storing results and accessing history
        """
        
        self.logger = logging.getLogger('CrowdEstimator')
        self.db_connection = db_connection
        
        # Device penetration rates (what fraction of people carry detectable devices)
        # These values are based on survey data and field studies
        self.penetration_rates = {
            'mobile_phone_wifi': 0.85,        # 85% of people have WiFi-enabled phones
            'mobile_phone_bluetooth': 0.30,   # 30% have discoverable Bluetooth
            'mobile_phone_cellular': 0.95,    # 95% have cellular service
            'iot_device': 0.15,              # 15% of people carry IoT devices
        }
        
        # Multiple device ownership rates (how many devices per person)
        self.devices_per_person = {
            'mobile_phone_wifi': 1.2,        # Some people have multiple WiFi devices
            'mobile_phone_bluetooth': 1.1,   # Occasional multiple BT devices
            'mobile_phone_cellular': 1.05,   # Almost always one phone per person
            'iot_device': 0.8,              # Not everyone with IoT has phone
        }
        
        # Detection range estimates (in meters) for different technologies
        self.detection_ranges = {
            'mobile_phone_wifi': 150,         # WiFi detection range
            'mobile_phone_bluetooth': 80,     # Bluetooth detection range  
            'mobile_phone_cellular': 300,     # Cellular detection range
            'iot_device': 100,               # IoT device detection range
        }
        
        # Time-based visibility factors (what fraction of time devices are detectable)
        self.visibility_factors = {
            'mobile_phone_wifi': 0.70,       # WiFi not always transmitting
            'mobile_phone_bluetooth': 0.25,  # BT often not discoverable
            'mobile_phone_cellular': 0.60,   # Cellular transmits periodically
            'iot_device': 0.40,             # IoT devices transmit infrequently
        }
        
        # Initialize estimation models
        self.estimation_history = []
        self.environmental_baseline = {}
        
        # Load historical data for baseline establishment
        self._load_historical_baselines()
        
        self.logger.info("Crowd Estimator initialized")
    
    def estimate_crowd_size(self, device_detections: Dict[str, int], 
                           environmental_factors: Optional[Dict] = None,
                           spatial_info: Optional[Dict] = None) -> CrowdEstimate:
        """
        Generate comprehensive crowd size estimate from device detection data.
        
        This is the main estimation function that combines multiple statistical
        models to produce robust crowd estimates with uncertainty quantification.
        
        Args:
            device_detections: Dictionary of device type -> count
            environmental_factors: Weather, interference, etc.
            spatial_info: Coverage area, drone position, etc.
            
        Returns:
            CrowdEstimate object with full statistical analysis
        """
        
        current_time = datetime.now()
        self.logger.info(f"Starting crowd estimation at {current_time}")
        
        # Prepare default values for optional parameters
        if environmental_factors is None:
            environmental_factors = {}
        if spatial_info is None:
            spatial_info = {'coverage_area_sqm': 70000}  # Default ~150m radius
        
        # Apply multiple estimation methods
        estimation_methods = []
        
        # Method 1: Direct penetration rate correction
        direct_estimate = self._direct_penetration_estimation(device_detections)
        estimation_methods.append(('direct_penetration', direct_estimate))
        
        # Method 2: Bayesian inference combining multiple device types
        bayesian_estimate = self._bayesian_crowd_estimation(device_detections, environmental_factors)
        estimation_methods.append(('bayesian_inference', bayesian_estimate))
        
        # Method 3: Temporal pattern analysis
        temporal_estimate = self._temporal_pattern_estimation(device_detections)
        estimation_methods.append(('temporal_analysis', temporal_estimate))
        
        # Method 4: Spatial density modeling
        spatial_estimate = self._spatial_density_estimation(device_detections, spatial_info)
        estimation_methods.append(('spatial_modeling', spatial_estimate))
        
        # Combine estimates using ensemble approach
        final_estimate = self._ensemble_estimation(estimation_methods, device_detections, 
                                                  environmental_factors, spatial_info)
        
        # Store estimate in database for future analysis
        self._store_crowd_estimate(final_estimate)
        
        # Add to history for temporal modeling
        self.estimation_history.append(final_estimate)
        
        # Keep only recent history to avoid memory issues
        cutoff_time = current_time - timedelta(hours=24)
        self.estimation_history = [est for est in self.estimation_history 
                                  if est.timestamp > cutoff_time]
        
        self.logger.info(f"Crowd estimation complete: {final_estimate.estimated_people} people "
                        f"(confidence: {final_estimate.confidence_score:.3f})")
        
        return final_estimate
    
    def _direct_penetration_estimation(self, device_detections: Dict[str, int]) -> Tuple[float, Dict]:
        """
        Simple crowd estimation using direct penetration rate corrections.
        
        This method applies basic corrections for device penetration rates
        and multiple device ownership to convert device counts to people counts.
        """
        
        individual_estimates = {}
        confidence_scores = {}
        
        for device_type, device_count in device_detections.items():
            if device_count == 0:
                individual_estimates[device_type] = 0
                confidence_scores[device_type] = 0
                continue
            
            # Get penetration rate and devices per person
            penetration = self.penetration_rates.get(device_type, 0.5)
            devices_per_person = self.devices_per_person.get(device_type, 1.0)
            visibility = self.visibility_factors.get(device_type, 0.5)
            
            # Calculate people estimate: devices / (penetration * devices_per_person * visibility)
            people_estimate = device_count / (penetration * devices_per_person * visibility)
            
            # Calculate confidence based on device count and penetration rate
            # Higher device counts and higher penetration rates give more confidence
            base_confidence = min(0.9, 0.3 + device_count * 0.05)  # More devices = higher confidence
            penetration_confidence = penetration * 0.8  # Higher penetration = higher confidence
            
            final_confidence = (base_confidence + penetration_confidence) / 2
            
            individual_estimates[device_type] = people_estimate
            confidence_scores[device_type] = final_confidence
        
        # Combine estimates (take maximum to avoid double counting)
        if individual_estimates:
            combined_estimate = max(individual_estimates.values())
            # Weight confidence by the estimate used
            max_device_type = max(individual_estimates.items(), key=lambda x: x[1])[0]
            combined_confidence = confidence_scores[max_device_type]
        else:
            combined_estimate = 0
            combined_confidence = 0
        
        estimation_details = {
            'individual_estimates': individual_estimates,
            'confidence_scores': confidence_scores,
            'penetration_rates_used': self.penetration_rates,
            'method': 'direct_penetration'
        }
        
        return combined_estimate, estimation_details
    
    def _bayesian_crowd_estimation(self, device_detections: Dict[str, int], 
                                 environmental_factors: Dict) -> Tuple[float, Dict]:
        """
        Bayesian inference approach to crowd estimation.
        
        This method uses Bayesian statistics to combine evidence from multiple
        device types while properly accounting for uncertainty and prior knowledge.
        """
        
        # Prior distribution: what crowd sizes are typically expected
        # This could be learned from historical data or set based on venue type
        prior_mean = 20  # Expected typical crowd size
        prior_std = 15   # Uncertainty in prior expectation
        
        # Initialize Bayesian inference
        posterior_samples = []
        
        # For each device type, calculate likelihood of observed detections
        # given different crowd sizes
        for device_type, observed_count in device_detections.items():
            if observed_count == 0:
                continue
            
            penetration = self.penetration_rates.get(device_type, 0.5)
            visibility = self.visibility_factors.get(device_type, 0.5)
            devices_per_person = self.devices_per_person.get(device_type, 1.0)
            
            # Environmental adjustment factors
            weather_factor = environmental_factors.get('weather_impact', 1.0)
            interference_factor = environmental_factors.get('interference_level', 1.0)
            
            effective_detection_rate = penetration * visibility * devices_per_person
            effective_detection_rate *= weather_factor * interference_factor
            
            # Generate samples from likelihood distribution
            # For each possible crowd size, what's the probability of seeing observed_count devices?
            crowd_size_samples = np.random.normal(prior_mean, prior_std, 1000)
            crowd_size_samples = np.maximum(crowd_size_samples, 0)  # No negative crowds
            
            likelihood_weights = []
            for crowd_size in crowd_size_samples:
                expected_devices = crowd_size * effective_detection_rate
                # Use Poisson likelihood for device counts
                if expected_devices > 0:
                    likelihood = stats.poisson.pmf(observed_count, expected_devices)
                else:
                    likelihood = 1.0 if observed_count == 0 else 0.001
                likelihood_weights.append(likelihood)
            
            # Normalize weights and sample from posterior
            likelihood_weights = np.array(likelihood_weights)
            if np.sum(likelihood_weights) > 0:
                likelihood_weights /= np.sum(likelihood_weights)
                
                # Sample from posterior distribution
                posterior_indices = np.random.choice(len(crowd_size_samples), 
                                                   size=500, p=likelihood_weights)
                device_posterior_samples = crowd_size_samples[posterior_indices]
                posterior_samples.extend(device_posterior_samples)
        
        if posterior_samples:
            # Combine all posterior samples
            combined_posterior = np.array(posterior_samples)
            
            # Calculate final estimate and confidence
            bayesian_estimate = np.mean(combined_posterior)
            posterior_std = np.std(combined_posterior)
            
            # Confidence based on posterior variance
            confidence = max(0.1, min(0.9, 1.0 - posterior_std / bayesian_estimate))
            
            estimation_details = {
                'posterior_mean': bayesian_estimate,
                'posterior_std': posterior_std,
                'confidence_interval_95': [np.percentile(combined_posterior, 2.5),
                                         np.percentile(combined_posterior, 97.5)],
                'sample_count': len(combined_posterior),
                'method': 'bayesian_inference'
            }
        else:
            bayesian_estimate = 0
            confidence = 0
            estimation_details = {'method': 'bayesian_inference', 'status': 'no_valid_data'}
        
        return bayesian_estimate, estimation_details
    
    def _temporal_pattern_estimation(self, device_detections: Dict[str, int]) -> Tuple[float, Dict]:
        """
        Estimate crowd size using temporal patterns in device visibility.
        
        This method analyzes how device detection patterns change over time
        to infer crowd dynamics and improve estimation accuracy.
        """
        
        if len(self.estimation_history) < 3:
            # Not enough historical data for temporal analysis
            return 0, {'method': 'temporal_analysis', 'status': 'insufficient_history'}
        
        # Analyze recent trends in device detections
        recent_history = self.estimation_history[-10:]  # Last 10 estimates
        
        temporal_estimates = []
        
        for device_type, current_count in device_detections.items():
            if current_count == 0:
                continue
            
            # Extract historical device counts for this type
            historical_counts = []
            for hist_estimate in recent_history:
                hist_detection = hist_estimate.detection_summary.get(device_type, 0)
                historical_counts.append(hist_detection)
            
            if not historical_counts:
                continue
            
            # Calculate trend and variability
            historical_counts = np.array(historical_counts)
            mean_historical = np.mean(historical_counts)
            std_historical = np.std(historical_counts)
            
            # Adjust current estimate based on historical pattern
            if mean_historical > 0:
                # Current count relative to historical average
                relative_change = current_count / mean_historical
                
                # If current count is unusually high/low, adjust confidence
                z_score = abs(current_count - mean_historical) / max(std_historical, 1)
                temporal_confidence = max(0.2, 1.0 - z_score * 0.1)
                
                # Base estimation on historical crowd estimates for this device count
                historical_crowds = [est.estimated_people for est in recent_history]
                if historical_crowds:
                    # Weight recent estimates more heavily
                    weights = np.exp(np.linspace(-1, 0, len(historical_crowds)))
                    weighted_crowd = np.average(historical_crowds, weights=weights)
                    
                    # Adjust for current relative change
                    temporal_estimate = weighted_crowd * relative_change
                    temporal_estimates.append((temporal_estimate, temporal_confidence))
        
        if temporal_estimates:
            # Combine temporal estimates
            estimates, confidences = zip(*temporal_estimates)
            
            # Weight by confidence
            total_confidence = sum(confidences)
            if total_confidence > 0:
                weighted_estimate = sum(est * conf for est, conf in temporal_estimates) / total_confidence
                combined_confidence = np.mean(confidences)
            else:
                weighted_estimate = np.mean(estimates)
                combined_confidence = 0.3
            
            estimation_details = {
                'temporal_estimate': weighted_estimate,
                'individual_estimates': estimates,
                'confidence_scores': confidences,
                'historical_data_points': len(recent_history),
                'method': 'temporal_analysis'
            }
        else:
            weighted_estimate = 0
            combined_confidence = 0
            estimation_details = {'method': 'temporal_analysis', 'status': 'no_temporal_data'}
        
        return weighted_estimate, estimation_details
    
    def _spatial_density_estimation(self, device_detections: Dict[str, int], 
                                  spatial_info: Dict) -> Tuple[float, Dict]:
        """
        Estimate crowd size using spatial density modeling.
        
        This method considers the physical area covered by detection and
        estimates crowd density based on device spatial distribution.
        """
        
        coverage_area = spatial_info.get('coverage_area_sqm', 70000)  # m²
        drone_altitude = spatial_info.get('altitude_m', 100)  # meters
        
        # Adjust detection ranges based on altitude and environmental factors
        altitude_factor = max(0.5, min(2.0, drone_altitude / 100))  # Optimal at 100m
        
        spatial_estimates = []
        
        for device_type, device_count in device_detections.items():
            if device_count == 0:
                continue
            
            # Get base detection range for this device type
            base_range = self.detection_ranges.get(device_type, 100)
            effective_range = base_range * altitude_factor
            
            # Calculate effective coverage area
            effective_area = np.pi * effective_range ** 2
            actual_coverage = min(coverage_area, effective_area)
            
            # Estimate device density per square meter
            device_density = device_count / actual_coverage
            
            # Convert to people density using penetration rates
            penetration = self.penetration_rates.get(device_type, 0.5)
            visibility = self.visibility_factors.get(device_type, 0.5)
            devices_per_person = self.devices_per_person.get(device_type, 1.0)
            
            people_density = device_density / (penetration * visibility * devices_per_person)
            
            # Scale to total coverage area
            spatial_people_estimate = people_density * coverage_area
            
            # Confidence based on coverage overlap and device count
            coverage_confidence = min(1.0, actual_coverage / coverage_area)
            count_confidence = min(0.9, 0.2 + device_count * 0.05)
            spatial_confidence = (coverage_confidence + count_confidence) / 2
            
            spatial_estimates.append((spatial_people_estimate, spatial_confidence, device_type))
        
        if spatial_estimates:
            # Combine spatial estimates
            estimates, confidences, device_types = zip(*spatial_estimates)
            
            # Weight by confidence and take maximum (avoid double counting)
            max_estimate_idx = np.argmax(estimates)
            final_spatial_estimate = estimates[max_estimate_idx]
            final_confidence = confidences[max_estimate_idx]
            
            estimation_details = {
                'spatial_estimate': final_spatial_estimate,
                'coverage_area_sqm': coverage_area,
                'effective_ranges': {dt: self.detection_ranges.get(dt, 100) * altitude_factor 
                                   for dt in device_types},
                'altitude_factor': altitude_factor,
                'primary_device_type': device_types[max_estimate_idx],
                'method': 'spatial_modeling'
            }
        else:
            final_spatial_estimate = 0
            final_confidence = 0
            estimation_details = {'method': 'spatial_modeling', 'status': 'no_spatial_data'}
        
        return final_spatial_estimate, estimation_details
    
    def _ensemble_estimation(self, estimation_methods: List[Tuple[str, Tuple[float, Dict]]], 
                           device_detections: Dict[str, int],
                           environmental_factors: Dict,
                           spatial_info: Dict) -> CrowdEstimate:
        """
        Combine multiple estimation methods using ensemble averaging.
        
        This method weighs different estimation approaches based on their
        individual confidence scores and data availability to produce
        a robust final estimate with proper uncertainty quantification.
        """
        
        current_time = datetime.now()
        
        # Extract estimates and details
        valid_estimates = []
        estimation_details = {}
        
        for method_name, (estimate, details) in estimation_methods:
            estimation_details[method_name] = details
            
            if estimate > 0 and 'status' not in details:
                # Calculate method weight based on data quality and confidence
                method_weight = self._calculate_method_weight(method_name, details, device_detections)
                valid_estimates.append((estimate, method_weight, method_name))
        
        if valid_estimates:
            # Calculate weighted average
            estimates, weights, methods = zip(*valid_estimates)
            
            total_weight = sum(weights)
            if total_weight > 0:
                weighted_average = sum(est * weight for est, weight in zip(estimates, weights)) / total_weight
                
                # Calculate uncertainty from estimate spread
                estimate_variance = np.var(estimates)
                uncertainty_factor = min(0.3, estimate_variance / max(weighted_average, 1) ** 2)
                
                # Overall confidence based on method agreement and weights
                method_agreement = 1.0 - (np.std(estimates) / max(np.mean(estimates), 1))
                weight_confidence = total_weight / len(estimation_methods)  # Fraction of methods contributing
                overall_confidence = (method_agreement + weight_confidence) / 2
                overall_confidence = max(0.1, min(0.9, overall_confidence))
                
                # Calculate confidence intervals using bootstrap sampling
                confidence_low, confidence_high = self._calculate_confidence_intervals(
                    estimates, weights, weighted_average, uncertainty_factor)
                
                primary_method = methods[np.argmax(weights)]
                
            else:
                weighted_average = np.mean(estimates)
                overall_confidence = 0.3
                confidence_low = int(weighted_average * 0.7)
                confidence_high = int(weighted_average * 1.3)
                primary_method = "ensemble_unweighted"
        else:
            # No valid estimates
            weighted_average = 0
            overall_confidence = 0
            confidence_low = 0
            confidence_high = 0
            primary_method = "no_valid_estimates"
        
        # Create comprehensive crowd estimate
        crowd_estimate = CrowdEstimate(
            timestamp=current_time,
            estimated_people=int(round(weighted_average)),
            confidence_interval_low=confidence_low,
            confidence_interval_high=confidence_high,
            confidence_score=overall_confidence,
            contributing_factors={
                'estimation_methods': estimation_details,
                'method_weights': {method: weight for _, weight, method in valid_estimates} if valid_estimates else {},
                'primary_method': primary_method
            },
            detection_summary=device_detections,
            environmental_conditions=environmental_factors,
            spatial_coverage=spatial_info,
            estimation_method="ensemble_bayesian"
        )
        
        return crowd_estimate
    
    def _calculate_method_weight(self, method_name: str, details: Dict, 
                               device_detections: Dict[str, int]) -> float:
        """
        Calculate the weight to assign to each estimation method.
        
        Different methods perform better under different conditions,
        so we weight them based on data quality and expected reliability.
        """
        
        base_weights = {
            'direct_penetration': 0.6,    # Simple but reliable
            'bayesian_inference': 0.9,    # Sophisticated, accounts for uncertainty
            'temporal_analysis': 0.7,     # Good when enough history available
            'spatial_modeling': 0.8       # Good with accurate spatial information
        }
        
        base_weight = base_weights.get(method_name, 0.5)
        
        # Adjust weight based on data quality
        data_quality_factor = 1.0
        
        # More detected devices = higher confidence
        total_devices = sum(device_detections.values())
        if total_devices > 0:
            device_factor = min(1.2, 1.0 + total_devices * 0.02)
            data_quality_factor *= device_factor
        
        # Method-specific adjustments
        if method_name == 'temporal_analysis':
            # Temporal analysis requires sufficient history
            history_points = details.get('historical_data_points', 0)
            if history_points < 5:
                data_quality_factor *= 0.5
            elif history_points > 10:
                data_quality_factor *= 1.2
        
        elif method_name == 'bayesian_inference':
            # Bayesian method benefits from multiple device types
            device_types = len([k for k, v in device_detections.items() if v > 0])
            if device_types > 1:
                data_quality_factor *= 1.1
        
        elif method_name == 'spatial_modeling':
            # Spatial modeling requires good coverage information
            if 'coverage_area_sqm' in details:
                data_quality_factor *= 1.1
        
        final_weight = base_weight * data_quality_factor
        return max(0.1, min(2.0, final_weight))  # Clamp to reasonable range
    
    def _calculate_confidence_intervals(self, estimates: List[float], weights: List[float],
                                      central_estimate: float, uncertainty_factor: float) -> Tuple[int, int]:
        """
        Calculate confidence intervals using bootstrap sampling and uncertainty propagation.
        """
        
        # Generate bootstrap samples
        n_bootstrap = 1000
        bootstrap_estimates = []
        
        for _ in range(n_bootstrap):
            # Sample with replacement, weighted by method confidence
            sampled_estimates = np.random.choice(estimates, size=len(estimates), 
                                               replace=True, p=np.array(weights)/np.sum(weights))
            bootstrap_mean = np.mean(sampled_estimates)
            
            # Add uncertainty noise
            noise = np.random.normal(0, central_estimate * uncertainty_factor)
            bootstrap_estimates.append(bootstrap_mean + noise)
        
        # Calculate percentiles
        confidence_low = max(0, int(np.percentile(bootstrap_estimates, 2.5)))
        confidence_high = int(np.percentile(bootstrap_estimates, 97.5))
        
        return confidence_low, confidence_high
    
    def _store_crowd_estimate(self, estimate: CrowdEstimate):
        """Store crowd estimate in database for historical analysis"""
        try:
            cursor = self.db_connection.cursor()
            
            cursor.execute('''
                INSERT INTO crowd_estimates 
                (timestamp, scan_session_id, estimated_people, confidence_level, 
                 detection_method, coverage_area_sqm, device_counts, 
                 environmental_factors, gps_latitude, gps_longitude, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                estimate.timestamp.isoformat(),
                f"session_{estimate.timestamp.strftime('%Y%m%d_%H%M')}",
                estimate.estimated_people,
                estimate.confidence_score,
                estimate.estimation_method,
                estimate.spatial_coverage.get('coverage_area_sqm', 0),
                json.dumps(estimate.detection_summary),
                json.dumps(estimate.environmental_conditions),
                estimate.spatial_coverage.get('gps_latitude'),
                estimate.spatial_coverage.get('gps_longitude'),
                json.dumps(estimate.contributing_factors)
            ))
            
            self.db_connection.commit()
            self.logger.debug(f"Stored crowd estimate in database: {estimate.estimated_people} people")
            
        except Exception as e:
            self.logger.error(f"Failed to store crowd estimate: {e}")
    
    def _load_historical_baselines(self):
        """Load historical data to establish baseline expectations"""
        try:
            cursor = self.db_connection.cursor()
            
            # Load recent estimates for baseline calculation
            cursor.execute('''
                SELECT estimated_people, confidence_level, device_counts, timestamp
                FROM crowd_estimates 
                WHERE timestamp > datetime('now', '-30 days')
                ORDER BY timestamp DESC
                LIMIT 1000
            ''')
            
            results = cursor.fetchall()
            
            if results:
                historical_estimates = [row[0] for row in results]
                self.environmental_baseline = {
                    'typical_crowd_size': np.mean(historical_estimates),
                    'crowd_size_std': np.std(historical_estimates),
                    'data_points': len(historical_estimates)
                }
                
                self.logger.info(f"Loaded {len(results)} historical estimates for baseline")
            else:
                self.environmental_baseline = {
                    'typical_crowd_size': 15,
                    'crowd_size_std': 10,
                    'data_points': 0
                }
                self.logger.info("No historical data available, using default baseline")
                
        except Exception as e:
            self.logger.warning(f"Failed to load historical baselines: {e}")
            self.environmental_baseline = {
                'typical_crowd_size': 15,
                'crowd_size_std': 10, 
                'data_points': 0
            }
