#!/usr/bin/env python3
"""
Main Crowd Analysis Application
==============================

This is the primary application that coordinates all components of the
crowd analysis system to provide real-time crowd size estimates from
RTL-SDR radio frequency data.

The application orchestrates:
1. RTL-SDR signal collection and processing
2. Device detection and classification
3. Crowd size estimation with uncertainty quantification
4. Data logging and result visualization
5. Real-time monitoring and alerting

Usage:
    python3 crowd_analyzer_main.py [options]

Options:
    --duration MINUTES    How long to run analysis (default: 30 minutes)
    --scan-interval SECONDS    Time between scans (default: 60 seconds)
    --frequencies FREQ1,FREQ2  Custom frequency list to scan
    --output-file PATH    Save results to file
    --verbose             Enable detailed logging
"""

import sys
import argparse
import asyncio
import signal
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import sqlite3

# Import our custom modules
sys.path.append('signal_processing')
sys.path.append('crowd_estimation')

from signal_processing.rtl_sdr_analyzer import RTLSDRSignalAnalyzer
from signal_processing.device_classifier import DeviceClassifier
from crowd_estimation.crowd_estimator import CrowdEstimator

class CrowdAnalysisSystem:
    """
    Main coordination class for the complete crowd analysis system.
    
    This class manages the entire analysis pipeline from raw RTL-SDR data
    to final crowd estimates, coordinating between signal processing,
    device classification, and crowd estimation components.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize the complete crowd analysis system.
        
        Args:
            config: Configuration dictionary with system parameters
        """
        
        self.config = config
        self.logger = self._setup_logging()
        self.running = False
        
        # Initialize database connection
        self.db_connection = sqlite3.connect(config.get('database_path', '../data/crowd_analysis.db'))
        
        # Initialize all system components
        self.signal_analyzer = RTLSDRSignalAnalyzer(device_index=0)
        self.device_classifier = DeviceClassifier(learning_mode=True)
        self.crowd_estimator = CrowdEstimator(self.db_connection)
        
        # Analysis results storage
        self.analysis_results = []
        self.session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Frequency bands to scan
        if 'custom_frequencies' in config:
            self.scan_frequencies = config['custom_frequencies']
        else:
            self.scan_frequencies = [
                ('Cellular 700MHz', 750e6),
                ('Cellular 900MHz', 925e6),
                #('Cellular 1800MHz', 1800e6),
                #('WiFi 2.4GHz Ch1', 2.412e9),
                #('WiFi 2.4GHz Ch6', 2.437e9), 
                #('WiFi 2.4GHz Ch11', 2.462e9),
                #('Bluetooth', 2.44e9)
            ]
        
        self.logger.info(f"Crowd Analysis System initialized - Session: {self.session_id}")
    
    def _setup_logging(self) -> logging.Logger:
        """Configure comprehensive logging for the application"""
        
        # Create logger
        logger = logging.getLogger('CrowdAnalysisSystem')
        
        if self.config.get('verbose', False):
            logger.setLevel(logging.DEBUG)
        else:
            logger.setLevel(logging.INFO)
        
        # Create file handler
        import os
        os.makedirs('../logs', exist_ok=True)
        
        log_filename = f"../logs/crowd_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        file_handler = logging.FileHandler(log_filename)
        file_handler.setLevel(logging.DEBUG)
        
        # Create console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Create formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        # Add handlers
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
        return logger
    
    async def initialize_system(self) -> bool:
        """
        Initialize all system components and verify they're working correctly.
        
        Returns:
            bool: True if initialization successful, False otherwise
        """
        
        self.logger.info("Initializing crowd analysis system...")
        
        try:
            # Initialize RTL-SDR
            if not self.signal_analyzer.initialize_rtl_sdr():
                self.logger.error("Failed to initialize RTL-SDR device")
                return False
            
            self.logger.info("✅ RTL-SDR initialized successfully")
            
            # Test signal collection on each frequency
            self.logger.info("Testing signal collection across frequency bands...")
            
            for band_name, frequency in self.scan_frequencies:
                try:
                    # Quick test collection
                    self.signal_analyzer.sdr.center_freq = frequency
                    await asyncio.sleep(0.5)  # Allow frequency to settle
                    
                    test_samples = self.signal_analyzer.sdr.read_samples(1024)
                    
                    if len(test_samples) == 1024:
                        self.logger.debug(f"✅ {band_name} ({frequency/1e6:.1f} MHz) - OK")
                    else:
                        self.logger.warning(f"⚠️  {band_name} - Sample collection issue")
                        
                except Exception as e:
                    self.logger.error(f"❌ {band_name} - Error: {e}")
                    return False
            
            self.logger.info("✅ All frequency bands tested successfully")
            
            # Initialize device classifier
            self.logger.info("✅ Device classifier ready")
            
            # Initialize crowd estimator
            self.logger.info("✅ Crowd estimator ready")
            
            self.logger.info("🚀 Crowd analysis system fully initialized and ready!")
            return True
            
        except Exception as e:
            self.logger.error(f"System initialization failed: {e}")
            return False
    
    async def run_single_analysis_cycle(self) -> Optional[Dict]:
        """
        Run one complete analysis cycle: signal collection → device classification → crowd estimation.
        
        Returns:
            Dictionary with analysis results, or None if analysis failed
        """
        
        cycle_start_time = datetime.now()
        self.logger.info(f"Starting analysis cycle at {cycle_start_time.strftime('%H:%M:%S')}")
        
        try:
            # Step 1: Collect and analyze signals from all frequency bands
            all_signal_detections = []
            
            for band_name, center_frequency in self.scan_frequencies:
                self.logger.info(f"🔍 Scanning {band_name} ({center_frequency/1e6:.1f} MHz)")
                
                # Set frequency and allow settling time
                self.signal_analyzer.sdr.center_freq = center_frequency
                await asyncio.sleep(0.3)
                
                # Collect samples (8 seconds per frequency)
                # Collect samples in smaller USB-friendly chunks to avoid LIBUSB_ERROR_NO_MEM
                TOTAL_CAPTURE_SECONDS = 4.0   # total seconds to capture per center (tunable)
                CHUNK_SECONDS = 0.5          # seconds per USB chunk (tunable)
                chunk_samples = int(max(1, self.signal_analyzer.sample_rate * CHUNK_SECONDS))
                num_chunks = max(1, int(TOTAL_CAPTURE_SECONDS / CHUNK_SECONDS))

                samples_chunks = []
                for chunk_idx in range(num_chunks):
                    try:
                        chunk = self.signal_analyzer.sdr.read_samples(chunk_samples)
                        samples_chunks.append(chunk)
                        # tiny pause to allow USB driver to settle
                        await asyncio.sleep(0.01)
                    except Exception as e:
                        self.logger.warning(
                            f"⚠️ Read error on chunk {chunk_idx+1}/{num_chunks} at {center_frequency/1e6:.3f} MHz: {e}"
                        )
                        # Attempt one best-effort reopen of the device (if methods exist)
                        try:
                            self.logger.info("Attempting to reopen RTL-SDR device after read failure...")
                            if hasattr(self.signal_analyzer, 'reopen'):
                                self.signal_analyzer.reopen()
                            elif hasattr(self.signal_analyzer, 'initialize_rtl_sdr'):
                                self.signal_analyzer.initialize_rtl_sdr()
                            else:
                                # last-resort: try to close the low-level object
                                try:
                                    if hasattr(self.signal_analyzer.sdr, 'close'):
                                        self.signal_analyzer.sdr.close()
                                except Exception:
                                    pass
                        except Exception as re:
                            self.logger.error(f"Failed to reopen device: {re}")
                        break  # give up on this band for this cycle

                # If we didn't get any chunks, skip this band and continue the outer loop
                if not samples_chunks:
                    self.logger.warning(f"No samples collected for {band_name} ({center_frequency/1e6:.3f} MHz); skipping this band.")
                    continue

                import numpy as _np  # local import to ensure availability here
                samples = _np.concatenate(samples_chunks)

                
                # Calculate power spectrum
                frequencies, power_spectrum = self.signal_analyzer.calculate_power_spectrum(
                    samples, center_frequency
                )
                
                # Detect signal peaks
                threshold = -75  # dBm threshold
                if center_frequency < 1e9:  # Lower threshold for cellular bands
                    threshold = -80
                
                detected_peaks = self.signal_analyzer.detect_signal_peaks(
                    frequencies, power_spectrum, threshold
                )
                
                self.logger.info(f"  📡 Detected {len(detected_peaks)} signals in {band_name}")
                
                # Add band information to each detection
                for peak in detected_peaks:
                    peak['frequency_band'] = band_name
                    peak['center_frequency'] = center_frequency
                
                all_signal_detections.extend(detected_peaks)
            
            self.logger.info(f"📊 Total signals detected across all bands: {len(all_signal_detections)}")
            
            # Step 2: Classify detected signals by device type
            device_classifications = {}
            classification_details = []
            
            for signal_detection in all_signal_detections:
                device_type, confidence = self.device_classifier.classify_signal(signal_detection)
                
                if device_type not in device_classifications:
                    device_classifications[device_type] = 0
                
                device_classifications[device_type] += 1
                
                classification_details.append({
                    'frequency': signal_detection['frequency'],
                    'power_dbm': signal_detection['power_dbm'],
                    'device_type': device_type,
                    'confidence': confidence,
                    'frequency_band': signal_detection['frequency_band']
                })
                
                # Update device profile in classifier
                device_id = f"{device_type}_{signal_detection['frequency']:.0f}"
                self.device_classifier.update_device_profile(
                    device_id, signal_detection, device_type, confidence
                )
            
            self.logger.info("📱 Device classification summary:")
            for device_type, count in device_classifications.items():
                self.logger.info(f"  {device_type}: {count} devices")
            
            # Step 3: Estimate crowd size from device classifications
            environmental_factors = {
                'weather_impact': 1.0,      # Could be adjusted based on weather data
                'interference_level': 1.0,  # Could be measured from noise floor
                'scan_duration': 8 * len(self.scan_frequencies)  # Total scan time
            }
            
            spatial_info = {
                'coverage_area_sqm': 70000,  # ~150m radius coverage
                'altitude_m': 100,           # Assumed drone altitude
                'gps_latitude': None,        # Would be filled in from GPS
                'gps_longitude': None
            }
            
            crowd_estimate = self.crowd_estimator.estimate_crowd_size(
                device_classifications, environmental_factors, spatial_info
            )
            
            # Step 4: Compile comprehensive results
            cycle_duration = (datetime.now() - cycle_start_time).total_seconds()
            
            analysis_result = {
                'timestamp': cycle_start_time.isoformat(),
                'session_id': self.session_id,
                'cycle_duration_seconds': cycle_duration,
                'signal_detections': {
                    'total_signals': len(all_signal_detections),
                    'by_frequency_band': {},
                    'detection_details': classification_details
                },
                'device_classifications': device_classifications,
                'crowd_estimate': crowd_estimate.to_dict(),
                'system_performance': {
                    'frequencies_scanned': len(self.scan_frequencies),
                    'successful_detections': len(all_signal_detections),
                    'classification_success_rate': len([d for d in classification_details if d['confidence'] > 0.5]) / max(len(classification_details), 1)
                }
            }
            
            # Add frequency band breakdown
            for band_name, _ in self.scan_frequencies:
                band_signals = [d for d in classification_details if d['frequency_band'] == band_name]
                analysis_result['signal_detections']['by_frequency_band'][band_name] = {
                    'signal_count': len(band_signals),
                    'avg_power_dbm': np.mean([s['power_dbm'] for s in band_signals]) if band_signals else 0,
                    'device_types': list(set([s['device_type'] for s in band_signals]))
                }
            
            # Display results
            self._display_analysis_results(analysis_result)
            
            # Store results
            self.analysis_results.append(analysis_result)
            
            self.logger.info(f"✅ Analysis cycle completed in {cycle_duration:.1f} seconds")
            
            return analysis_result
            
        except Exception as e:
            self.logger.error(f"Analysis cycle failed: {e}")
            return None
    
    def _display_analysis_results(self, results: Dict):
        """Display analysis results in a user-friendly format"""
        
        crowd_est = results['crowd_estimate']
        
        print("\n" + "="*70)
        print("🎯 CROWD ANALYSIS RESULTS")
        print("="*70)
        print(f"⏰ Time: {datetime.fromisoformat(results['timestamp']).strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"👥 Estimated People: {crowd_est['estimated_people']}")
        print(f"📊 Confidence: {crowd_est['confidence_score']:.1%}")
        print(f"📈 Range: {crowd_est['confidence_interval_low']} - {crowd_est['confidence_interval_high']} people")
        
        print(f"\n📱 DEVICE DETECTION SUMMARY:")
        device_counts = results['device_classifications']
        for device_type, count in sorted(device_counts.items(), key=lambda x: x[1], reverse=True):
            if count > 0:
                print(f"  {device_type.replace('_', ' ').title()}: {count} devices")
        
        print(f"\n📡 SIGNAL ANALYSIS:")
        print(f"  Total Signals Detected: {results['signal_detections']['total_signals']}")
        print(f"  Scan Duration: {results['cycle_duration_seconds']:.1f} seconds")
        print(f"  Classification Success: {results['system_performance']['classification_success_rate']:.1%}")
        
        print(f"\n🎚️ FREQUENCY BAND BREAKDOWN:")
        for band_name, band_data in results['signal_detections']['by_frequency_band'].items():
            if band_data['signal_count'] > 0:
                print(f"  {band_name}: {band_data['signal_count']} signals "
                      f"(avg: {band_data['avg_power_dbm']:.1f} dBm)")
        
        print("="*70)
    
    async def run_continuous_monitoring(self, duration_minutes: int = 30, 
                                       scan_interval_seconds: int = 60):
        """
        Run continuous crowd monitoring for specified duration.
        
        Args:
            duration_minutes: How long to run monitoring
            scan_interval_seconds: Time between analysis cycles
        """
        
        self.running = True
        start_time = datetime.now()
        end_time = start_time + timedelta(minutes=duration_minutes)
        
        self.logger.info(f"🚀 Starting continuous monitoring for {duration_minutes} minutes")
        self.logger.info(f"📅 Scan interval: {scan_interval_seconds} seconds")
        self.logger.info(f"⏰ End time: {end_time.strftime('%H:%M:%S')}")
        
        cycle_count = 0
        successful_cycles = 0
        
        try:
            while self.running and datetime.now() < end_time:
                cycle_count += 1
                
                print(f"\n🔄 ANALYSIS CYCLE {cycle_count}")
                print(f"⏰ {datetime.now().strftime('%H:%M:%S')} - "
                      f"Time remaining: {(end_time - datetime.now()).total_seconds()/60:.1f} minutes")
                
                # Run analysis cycle
                result = await self.run_single_analysis_cycle()
                
                if result:
                    successful_cycles += 1
                    
                    # Save intermediate results
                    if self.config.get('save_results', True):
                        await self._save_results_to_file(result)
                
                # Wait for next cycle (unless this is the last one)
                if datetime.now() < end_time and self.running:
                    self.logger.info(f"⏳ Waiting {scan_interval_seconds} seconds until next scan...")
                    
                    # Use asyncio.sleep with periodic checks for shutdown
                    for _ in range(scan_interval_seconds):
                        if not self.running:
                            break
                        await asyncio.sleep(1)
        
        except asyncio.CancelledError:
            self.logger.info("Monitoring cancelled by user")
        except Exception as e:
            self.logger.error(f"Monitoring error: {e}")
        finally:
            self.running = False
        
        # Generate final summary report
        await self._generate_session_summary(cycle_count, successful_cycles)
    
    async def _save_results_to_file(self, result: Dict):
        """Save analysis results to JSON file"""
        
        try:
            import os
            os.makedirs('../data/results', exist_ok=True)
            
            # Individual result file
            timestamp_str = datetime.fromisoformat(result['timestamp']).strftime('%Y%m%d_%H%M%S')
            filename = f"../data/results/analysis_{self.session_id}_{timestamp_str}.json"
            
            with open(filename, 'w') as f:
                json.dump(result, f, indent=2, default=str)
            
            # Append to session file
            session_file = f"../data/results/session_{self.session_id}.jsonl"
            with open(session_file, 'a') as f:
                json.dump(result, f, default=str)
                f.write('\n')
                
        except Exception as e:
            self.logger.error(f"Failed to save results: {e}")
    
    async def _generate_session_summary(self, total_cycles: int, successful_cycles: int):
        """Generate comprehensive summary of the monitoring session"""
        
        self.logger.info(f"\n{'='*70}")
        self.logger.info("📋 SESSION SUMMARY")
        self.logger.info(f"{'='*70}")
        
        self.logger.info(f"Session ID: {self.session_id}")
        self.logger.info(f"Total Cycles: {total_cycles}")
        self.logger.info(f"Successful Cycles: {successful_cycles}")
        self.logger.info(f"Success Rate: {successful_cycles/max(total_cycles,1):.1%}")
        
        if self.analysis_results:
            # Calculate statistics
            crowd_estimates = [r['crowd_estimate']['estimated_people'] for r in self.analysis_results]
            confidence_scores = [r['crowd_estimate']['confidence_score'] for r in self.analysis_results]
            
            self.logger.info(f"\n📊 CROWD ANALYSIS STATISTICS:")
            self.logger.info(f"Average Crowd Size: {np.mean(crowd_estimates):.1f} people")
            self.logger.info(f"Peak Crowd Size: {max(crowd_estimates)} people")
            self.logger.info(f"Minimum Crowd Size: {min(crowd_estimates)} people")
            self.logger.info(f"Average Confidence: {np.mean(confidence_scores):.1%}")
            
            # Device detection statistics
            all_device_types = set()
            for result in self.analysis_results:
                all_device_types.update(result['device_classifications'].keys())
            
            self.logger.info(f"\n📱 DEVICE DETECTION STATISTICS:")
            for device_type in sorted(all_device_types):
                device_counts = [r['device_classifications'].get(device_type, 0) 
                               for r in self.analysis_results]
                if any(device_counts):
                    self.logger.info(f"{device_type.replace('_', ' ').title()}: "
                                   f"avg={np.mean(device_counts):.1f}, "
                                   f"max={max(device_counts)}")
            
            # Save comprehensive summary
            summary = {
                'session_id': self.session_id,
                'start_time': self.analysis_results[0]['timestamp'],
                'end_time': self.analysis_results[-1]['timestamp'],
                'total_cycles': total_cycles,
                'successful_cycles': successful_cycles,
                'crowd_statistics': {
                    'mean': float(np.mean(crowd_estimates)),
                    'std': float(np.std(crowd_estimates)),
                    'min': int(min(crowd_estimates)),
                    'max': int(max(crowd_estimates)),
                    'median': float(np.median(crowd_estimates))
                },
                'confidence_statistics': {
                    'mean': float(np.mean(confidence_scores)),
                    'std': float(np.std(confidence_scores)),
                    'min': float(min(confidence_scores)),
                    'max': float(max(confidence_scores))
                },
                'device_detection_summary': {
                    device_type: {
                        'total_detections': sum(r['device_classifications'].get(device_type, 0) 
                                              for r in self.analysis_results),
                        'average_per_cycle': float(np.mean([r['device_classifications'].get(device_type, 0) 
                                                          for r in self.analysis_results])),
                        'detection_frequency': sum(1 for r in self.analysis_results 
                                                 if r['device_classifications'].get(device_type, 0) > 0) / len(self.analysis_results)
                    }
                    for device_type in all_device_types
                }
            }
            
            # Save summary to file
            try:
                import os
                os.makedirs('../data/summaries', exist_ok=True)
                
                summary_file = f"../data/summaries/session_summary_{self.session_id}.json"
                with open(summary_file, 'w') as f:
                    json.dump(summary, f, indent=2, default=str)
                
                self.logger.info(f"💾 Session summary saved to: {summary_file}")
                
            except Exception as e:
                self.logger.error(f"Failed to save session summary: {e}")
        
        self.logger.info(f"{'='*70}")
    
    def shutdown(self):
        """Gracefully shutdown the crowd analysis system"""
        
        self.logger.info("🛑 Shutting down crowd analysis system...")
        self.running = False
        
        try:
            if hasattr(self.signal_analyzer, 'sdr') and self.signal_analyzer.sdr:
                self.signal_analyzer.sdr.close()
                self.logger.info("✅ RTL-SDR device closed")
            
            if self.db_connection:
                self.db_connection.close()
                self.logger.info("✅ Database connection closed")
                
            self.logger.info("✅ Shutdown complete")
            
        except Exception as e:
            self.logger.error(f"Error during shutdown: {e}")

# Signal handlers for graceful shutdown
current_system = None

def signal_handler(signum, frame):
    """Handle shutdown signals gracefully"""
    if current_system:
        print("\n🛑 Received shutdown signal, stopping analysis...")
        current_system.shutdown()

async def main():
    """Main application entry point"""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='RTL-SDR Crowd Analysis System')
    parser.add_argument('--duration', type=int, default=30, 
                       help='Analysis duration in minutes (default: 30)')
    parser.add_argument('--scan-interval', type=int, default=60,
                       help='Seconds between scans (default: 60)')
    parser.add_argument('--frequencies', type=str, 
                       help='Comma-separated list of frequencies to scan (Hz)')
    parser.add_argument('--output-file', type=str,
                       help='Output file path for results')
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Build configuration
    config = {
        'verbose': args.verbose,
        'save_results': True,
        'database_path': '../data/crowd_analysis.db'
    }
    
    if args.frequencies:
        # Parse custom frequencies
        try:
            freq_list = [float(f.strip()) for f in args.frequencies.split(',')]
            config['custom_frequencies'] = [(f"Custom {f/1e6:.1f}MHz", f) for f in freq_list]
        except ValueError:
            print("❌ Error: Invalid frequency format. Use comma-separated values in Hz.")
            return
    
    if args.output_file:
        config['output_file'] = args.output_file
    
    # Set up signal handlers for graceful shutdown
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    global current_system
    
    try:
        # Initialize crowd analysis system
        print("🚀 Starting RTL-SDR Crowd Analysis System")
        print("="*50)
        
        current_system = CrowdAnalysisSystem(config)
        
        # Initialize all components
        if not await current_system.initialize_system():
            print("❌ System initialization failed")
            return
        
        print("\n✅ System initialization complete!")
        print(f"📊 Starting analysis for {args.duration} minutes...")
        print(f"⏱️  Scan interval: {args.scan_interval} seconds")
        print("\nPress Ctrl+C to stop analysis early\n")
        
        # Run continuous monitoring
        await current_system.run_continuous_monitoring(
            duration_minutes=args.duration,
            scan_interval_seconds=args.scan_interval
        )
        
        print("✅ Analysis complete!")
        
    except KeyboardInterrupt:
        print("\n🛑 Analysis interrupted by user")
    except Exception as e:
        print(f"❌ System error: {e}")
        logging.exception("System error details:")
    finally:
        if current_system:
            current_system.shutdown()

if __name__ == "__main__":
    # Import numpy for statistics calculations
    import numpy as np
    
    # Run the async main function
    asyncio.run(main())
