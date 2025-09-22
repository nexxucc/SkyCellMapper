#!/usr/bin/env python3
"""
Hybrid Crowd Analysis System
============================

This system combines two powerful detection methods:

1. RTL-SDR Cellular Detection (24-1766 MHz):
   - Detects cellular network activity in GSM bands
   - Provides long-range crowd detection (up to 1-2 km)
   - Analyzes network activity patterns to estimate phone density

2. Raspberry Pi Native Wireless Scanning:
   - Direct WiFi network and device detection
   - Bluetooth Classic and Low Energy device discovery
   - High-accuracy device identification and classification

By combining both methods, we achieve:
- Extended detection range (cellular) + high accuracy (native wireless)
- Cross-validation between different detection methods
- Comprehensive coverage of all wireless technologies
- Robust crowd estimates with confidence intervals
"""

import sys
import asyncio
import logging
import sqlite3
import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import rtlsdr

# Import our custom modules
sys.path.append("signal_processing")
sys.path.append("crowd_estimation")

from cellular_analyzer import CellularBandAnalyzer
from pi5_wireless_scanner import Pi5WirelessScanner
from crowd_estimator import CrowdEstimator


class HybridCrowdAnalyzer:
    """
    Advanced crowd analysis system combining RTL-SDR and native Pi wireless capabilities.

    This system represents the optimal approach for crowd analysis on Raspberry Pi 5
    with an RTL-SDR device, leveraging the strengths of both technologies while
    working around their individual limitations.

    Architecture:
    - RTL-SDR focuses on cellular bands (700-1766 MHz)
    - Pi 5 handles WiFi and Bluetooth detection natively
    - Statistical fusion combines both data sources
    - Machine learning improves accuracy over time
    """

    def __init__(self, config: Dict):
        """
        Initialize the hybrid crowd analysis system.

        Args:
            config: Configuration dictionary with system parameters
        """

        self.config = config
        self.logger = self._setup_logging()
        self.running = False

        # Initialize database
        self.db_connection = sqlite3.connect(
            config.get("database_path", "../data/hybrid_crowd_analysis.db"),
            check_same_thread=False,
        )

        # Initialize RTL-SDR for cellular detection
        self.rtl_sdr = None
        self.cellular_analyzer = None

        # Initialize Pi 5 wireless scanner
        self.wireless_scanner = Pi5WirelessScanner(self.db_connection)

        # Initialize crowd estimator
        self.crowd_estimator = CrowdEstimator(self.db_connection)

        # Session tracking
        self.session_id = f"hybrid_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.analysis_results = []

        # Detection capabilities
        self.cellular_enabled = False
        self.wireless_enabled = False

        self.logger.info(
            f"Hybrid Crowd Analyzer initialized - Session: {self.session_id}"
        )

    def _setup_logging(self) -> logging.Logger:
        """Set up comprehensive logging for the hybrid system"""

        logger = logging.getLogger("HybridCrowdAnalyzer")
        logger.setLevel(
            logging.DEBUG if self.config.get("verbose", False) else logging.INFO
        )

        # File handler
        import os

        os.makedirs("../logs", exist_ok=True)

        log_file = (
            f"../logs/hybrid_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        )
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)

        # Formatter
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

        return logger

    async def initialize_system(self) -> bool:
        """
        Initialize all system components and check capabilities.

        Returns:
            bool: True if initialization successful
        """

        self.logger.info("🚀 Initializing Hybrid Crowd Analysis System")
        self.logger.info("=" * 60)

        initialization_success = True

        # Initialize RTL-SDR for cellular detection
        self.logger.info("📡 Initializing RTL-SDR for cellular detection...")

        try:
            self.rtl_sdr = rtlsdr.RtlSdr()
            self.rtl_sdr.sample_rate = 2.048e6
            self.rtl_sdr.gain = "auto"

            # Test RTL-SDR functionality
            self.rtl_sdr.center_freq = 900e6  # Test with GSM 900 band
            await asyncio.sleep(0.5)

            test_samples = self.rtl_sdr.read_samples(1024)

            if len(test_samples) == 1024:
                self.cellular_analyzer = CellularBandAnalyzer(self.rtl_sdr)
                self.cellular_enabled = True
                self.logger.info("✅ RTL-SDR cellular detection initialized")

                # Check frequency range compatibility
                self.logger.info("📊 RTL-SDR Frequency Range: 24-1766 MHz")
                self.logger.info("   ✅ GSM 850 (824-894 MHz): Available")
                self.logger.info("   ✅ GSM 900 (880-960 MHz): Available")
                self.logger.info("   ✅ DCS 1800 (1710-1766 MHz): Partial coverage")
                self.logger.info("   ❌ WiFi 2.4GHz (2400-2485 MHz): Out of range")
                self.logger.info("   ❌ Bluetooth (2400-2485 MHz): Out of range")
            else:
                self.logger.warning(
                    "⚠️ RTL-SDR test failed, cellular detection disabled"
                )
                initialization_success = False

        except Exception as e:
            self.logger.error(f"❌ RTL-SDR initialization failed: {e}")
            self.logger.info("📱 Continuing with wireless-only mode...")
            # Don't fail initialization - we can still use wireless scanning

        # Initialize Pi 5 wireless scanning
        self.logger.info("\n📱 Initializing Pi 5 native wireless scanning...")

        try:
            # The wireless scanner initializes itself and checks capabilities
            capabilities = self.wireless_scanner.system_capabilities

            if any(capabilities.values()):
                self.wireless_enabled = True
                self.logger.info("✅ Pi 5 wireless scanning initialized")

                # Show detailed capabilities
                if capabilities.get("wifi_interface"):
                    self.logger.info("   ✅ WiFi scanning: Available")
                else:
                    self.logger.info("   ❌ WiFi scanning: Not available")

                if capabilities.get("bluetooth_hardware") and capabilities.get(
                    "bluetooth_service"
                ):
                    self.logger.info("   ✅ Bluetooth scanning: Available")
                else:
                    self.logger.info(
                        "   ❌ Bluetooth scanning: Limited or not available"
                    )
            else:
                self.logger.warning("⚠️ No wireless capabilities detected")

        except Exception as e:
            self.logger.error(f"❌ Wireless scanner initialization failed: {e}")
            initialization_success = False

        # Summary of capabilities
        self.logger.info(f"\n📋 System Capabilities Summary:")
        self.logger.info(
            f"   RTL-SDR Cellular Detection: {'✅ Enabled' if self.cellular_enabled else '❌ Disabled'}"
        )
        self.logger.info(
            f"   Pi 5 Wireless Scanning: {'✅ Enabled' if self.wireless_enabled else '❌ Disabled'}"
        )

        if self.cellular_enabled and self.wireless_enabled:
            self.logger.info("🎉 Full hybrid system operational!")
            detection_range = "Combined range: 50m (WiFi/BT) + 1000m+ (Cellular)"
        elif self.wireless_enabled:
            self.logger.info("📱 Wireless-only mode operational")
            detection_range = "Detection range: 50-150m (WiFi/Bluetooth)"
        elif self.cellular_enabled:
            self.logger.info("📡 Cellular-only mode operational")
            detection_range = "Detection range: 500-1500m (Cellular)"
        else:
            self.logger.error("❌ No detection capabilities available")
            return False

        self.logger.info(f"📏 {detection_range}")
        self.logger.info("=" * 60)

        return initialization_success

    async def perform_hybrid_analysis(self) -> Optional[Dict]:
        """
        Perform comprehensive crowd analysis using all available detection methods.

        This method coordinates both RTL-SDR cellular detection and Pi wireless
        scanning, then fuses the results to produce the most accurate crowd estimate.

        Returns:
            Dictionary containing comprehensive analysis results
        """

        analysis_start = datetime.now()
        self.logger.info(
            f"🔄 Starting hybrid crowd analysis at {analysis_start.strftime('%H:%M:%S')}"
        )

        analysis_results = {
            "timestamp": analysis_start,
            "session_id": self.session_id,
            "cellular_results": {},
            "wireless_results": {},
            "hybrid_crowd_estimate": {},
            "performance_metrics": {},
        }

        try:
            # Phase 1: RTL-SDR Cellular Analysis
            if self.cellular_enabled:
                self.logger.info("📡 Phase 1: RTL-SDR Cellular Analysis")
                cellular_start = datetime.now()

                # Detect cellular crowd activity
                cellular_analysis = (
                    self.cellular_analyzer.detect_cellular_crowd_activity(
                        scan_duration=30
                    )
                )

                cellular_duration = (datetime.now() - cellular_start).total_seconds()

                analysis_results["cellular_results"] = {
                    "analysis_duration": cellular_duration,
                    "crowd_activity": cellular_analysis.get("overall_assessment", {}),
                    "band_activity": cellular_analysis.get("crowd_indicators", {}),
                    "estimated_devices": cellular_analysis.get(
                        "overall_assessment", {}
                    ).get("estimated_devices", 0),
                }

                self.logger.info(
                    f"   📊 Cellular analysis complete ({cellular_duration:.1f}s)"
                )
                self.logger.info(
                    f"   📱 Estimated cellular devices: {analysis_results['cellular_results']['estimated_devices']}"
                )

            # Phase 2: Pi 5 Native Wireless Scanning
            if self.wireless_enabled:
                self.logger.info("📱 Phase 2: Native Wireless Scanning")
                wireless_start = datetime.now()

                # Perform comprehensive wireless scan
                wireless_analysis = (
                    await self.wireless_scanner.comprehensive_wireless_scan(
                        scan_duration=30, session_id=self.session_id
                    )
                )

                wireless_duration = (datetime.now() - wireless_start).total_seconds()

                analysis_results["wireless_results"] = {
                    "scan_duration": wireless_duration,
                    "total_devices": wireless_analysis.get("total_unique_devices", 0),
                    "wifi_devices": wireless_analysis.get("wifi_results", {}),
                    "bluetooth_devices": wireless_analysis.get("bluetooth_results", {}),
                    "crowd_estimation": wireless_analysis.get("crowd_estimation", {}),
                }

                self.logger.info(
                    f"   📊 Wireless scan complete ({wireless_duration:.1f}s)"
                )
                self.logger.info(
                    f"   📱 Total wireless devices: {analysis_results['wireless_results']['total_devices']}"
                )

            # Phase 3: Hybrid Crowd Estimation
            self.logger.info("🔮 Phase 3: Hybrid Crowd Estimation")
            fusion_start = datetime.now()

            hybrid_estimate = await self._fuse_detection_results(analysis_results)

            fusion_duration = (datetime.now() - fusion_start).total_seconds()

            analysis_results["hybrid_crowd_estimate"] = hybrid_estimate

            # Performance metrics
            total_duration = (datetime.now() - analysis_start).total_seconds()
            analysis_results["performance_metrics"] = {
                "total_analysis_duration": total_duration,
                "cellular_analysis_time": analysis_results.get(
                    "cellular_results", {}
                ).get("analysis_duration", 0),
                "wireless_scan_time": analysis_results.get("wireless_results", {}).get(
                    "scan_duration", 0
                ),
                "fusion_processing_time": fusion_duration,
                "methods_used": [],
            }

            if self.cellular_enabled:
                analysis_results["performance_metrics"]["methods_used"].append(
                    "cellular_rtl_sdr"
                )
            if self.wireless_enabled:
                analysis_results["performance_metrics"]["methods_used"].append(
                    "native_wireless"
                )

            # Display results
            self._display_hybrid_results(analysis_results)

            # Store results
            self.analysis_results.append(analysis_results)
            await self._store_analysis_results(analysis_results)

            self.logger.info(
                f"✅ Hybrid analysis complete ({total_duration:.1f}s total)"
            )

            return analysis_results

        except Exception as e:
            self.logger.error(f"❌ Hybrid analysis failed: {e}")
            return None

    async def _fuse_detection_results(self, analysis_results: Dict) -> Dict:
        """
        Fuse results from cellular and wireless detection methods.

        This method implements a sophisticated fusion algorithm that combines
        evidence from both detection methods while accounting for their
        different characteristics and reliability levels.
        """

        cellular_results = analysis_results.get("cellular_results", {})
        wireless_results = analysis_results.get("wireless_results", {})

        # Prepare device counts for crowd estimator
        device_detections = {}
        confidence_factors = []
        estimation_methods = []

        # Cellular contribution
        if cellular_results:
            cellular_devices = cellular_results.get("estimated_devices", 0)
            cellular_confidence = cellular_results.get("crowd_activity", {}).get(
                "confidence", 0.0
            )

            if cellular_devices > 0:
                # Map cellular activity to device types understood by crowd estimator
                device_detections["mobile_phone_cellular"] = cellular_devices
                confidence_factors.append(("cellular", cellular_confidence))
                estimation_methods.append("cellular_network_analysis")

        # Wireless contribution
        if wireless_results:
            wireless_crowd = wireless_results.get("crowd_estimation", {})
            wireless_devices = wireless_crowd.get("device_breakdown", {})
            wireless_confidence = wireless_crowd.get("confidence", 0.0)

            # Add wireless device counts
            if "mobile_phones" in wireless_devices:
                device_detections["mobile_phone_wifi"] = wireless_devices[
                    "mobile_phones"
                ]

            if "laptops" in wireless_devices:
                device_detections["laptop_wifi"] = wireless_devices["laptops"]

            # Include Bluetooth devices if detected
            bluetooth_results = wireless_results.get("bluetooth_devices", {})
            if bluetooth_results.get("devices_detected", 0) > 0:
                # Estimate mobile devices from Bluetooth detections
                bt_mobile_estimate = max(
                    1, bluetooth_results.get("devices_detected", 0) // 2
                )
                device_detections["mobile_phone_bluetooth"] = bt_mobile_estimate

            if wireless_confidence > 0:
                confidence_factors.append(("wireless", wireless_confidence))
                estimation_methods.append("native_wireless_scanning")

        # Use crowd estimator to fuse the results
        if device_detections:
            environmental_factors = {
                "detection_methods": estimation_methods,
                "confidence_factors": dict(confidence_factors),
            }

            spatial_info = {
                "coverage_area_sqm": 100000,  # Larger area due to cellular range
                "detection_methods": estimation_methods,
            }

            crowd_estimate = self.crowd_estimator.estimate_crowd_size(
                device_detections, environmental_factors, spatial_info
            )

            # Convert to dictionary format
            hybrid_result = crowd_estimate.to_dict()

            # Add fusion-specific information
            hybrid_result["fusion_details"] = {
                "input_methods": estimation_methods,
                "device_source_breakdown": device_detections,
                "confidence_contributions": dict(confidence_factors),
                "fusion_algorithm": "statistical_bayesian_ensemble",
            }

        else:
            # No detections available
            hybrid_result = {
                "estimated_people": 0,
                "confidence_score": 0.0,
                "confidence_interval_low": 0,
                "confidence_interval_high": 0,
                "fusion_details": {
                    "status": "no_detections",
                    "available_methods": estimation_methods,
                },
            }

        return hybrid_result

    def _display_hybrid_results(self, results: Dict):
        """Display comprehensive results in user-friendly format"""

        print("\n" + "=" * 80)
        print("🎯 HYBRID CROWD ANALYSIS RESULTS")
        print("=" * 80)

        timestamp = results["timestamp"].strftime("%Y-%m-%d %H:%M:%S")
        print(f"⏰ Analysis Time: {timestamp}")
        print(f"🆔 Session ID: {results['session_id']}")

        # Hybrid estimate (main result)
        hybrid_est = results.get("hybrid_crowd_estimate", {})
        if hybrid_est.get("estimated_people", 0) > 0:
            print(f"\n👥 ESTIMATED PEOPLE: {hybrid_est['estimated_people']}")
            print(f"📊 Confidence: {hybrid_est.get('confidence_score', 0):.1%}")
            print(
                f"📈 Range: {hybrid_est.get('confidence_interval_low', 0)} - {hybrid_est.get('confidence_interval_high', 0)} people"
            )
        else:
            print(f"\n👥 ESTIMATED PEOPLE: No crowd detected")

        # Method breakdown
        print(f"\n📡 DETECTION METHOD BREAKDOWN:")

        # Cellular results
        cellular = results.get("cellular_results", {})
        if cellular:
            cellular_devices = cellular.get("estimated_devices", 0)
            print(f"  RTL-SDR Cellular Analysis:")
            print(f"    📱 Estimated cellular devices: {cellular_devices}")
            print(
                f"    📊 Activity level: {cellular.get('crowd_activity', {}).get('estimated_crowd_level', 'unknown')}"
            )
        else:
            print(f"  RTL-SDR Cellular Analysis: Not available")

        # Wireless results
        wireless = results.get("wireless_results", {})
        if wireless:
            total_wireless = wireless.get("total_devices", 0)
            wifi_devices = wireless.get("wifi_devices", {}).get("devices_detected", 0)
            bt_devices = wireless.get("bluetooth_devices", {}).get(
                "devices_detected", 0
            )

            print(f"  Pi 5 Native Wireless Scanning:")
            print(f"    📶 WiFi devices: {wifi_devices}")
            print(f"    🔵 Bluetooth devices: {bt_devices}")
            print(f"    📱 Total wireless devices: {total_wireless}")

            # Device categories
            crowd_est = wireless.get("crowd_estimation", {})
            if crowd_est:
                device_breakdown = crowd_est.get("device_breakdown", {})
                if device_breakdown:
                    print(f"    📊 Device breakdown:")
                    for category, count in device_breakdown.items():
                        if count > 0:
                            print(
                                f"      {category.replace('_', ' ').title()}: {count}"
                            )
        else:
            print(f"  Pi 5 Native Wireless: Not available")

        # Performance metrics
        perf = results.get("performance_metrics", {})
        if perf:
            print(f"\n⚡ PERFORMANCE METRICS:")
            print(
                f"  Total Analysis Time: {perf.get('total_analysis_duration', 0):.1f}s"
            )
            if perf.get("cellular_analysis_time", 0) > 0:
                print(f"  Cellular Analysis: {perf['cellular_analysis_time']:.1f}s")
            if perf.get("wireless_scan_time", 0) > 0:
                print(f"  Wireless Scanning: {perf['wireless_scan_time']:.1f}s")
            print(f"  Data Fusion: {perf.get('fusion_processing_time', 0):.1f}s")
            print(f"  Methods Used: {', '.join(perf.get('methods_used', []))}")

        print("=" * 80)

    async def _store_analysis_results(self, results: Dict):
        """Store analysis results to database and files"""

        try:
            # Store to database (reuse crowd_estimator's storage)
            if "hybrid_crowd_estimate" in results and results["hybrid_crowd_estimate"]:
                # Convert to CrowdEstimate object format for storage
                crowd_data = results["hybrid_crowd_estimate"]

                cursor = self.db_connection.cursor()
                cursor.execute(
                    """
                    INSERT INTO crowd_estimates 
                    (timestamp, scan_session_id, estimated_people, confidence_level,
                     detection_method, coverage_area_sqm, device_counts, environmental_factors,
                     notes)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                    (
                        results["timestamp"].isoformat(),
                        results["session_id"],
                        crowd_data.get("estimated_people", 0),
                        crowd_data.get("confidence_score", 0),
                        "hybrid_analysis",
                        100000,  # Large coverage area due to cellular
                        json.dumps(
                            crowd_data.get("fusion_details", {}).get(
                                "device_source_breakdown", {}
                            )
                        ),
                        json.dumps(
                            {
                                "cellular_results": results.get("cellular_results", {}),
                                "wireless_results": results.get("wireless_results", {}),
                                "performance_metrics": results.get(
                                    "performance_metrics", {}
                                ),
                            }
                        ),
                        "Hybrid RTL-SDR + Pi 5 native wireless analysis",
                    ),
                )

                self.db_connection.commit()

            # Store to JSON file
            import os

            os.makedirs("../data/hybrid_results", exist_ok=True)

            timestamp_str = results["timestamp"].strftime("%Y%m%d_%H%M%S")
            filename = f"../data/hybrid_results/hybrid_analysis_{timestamp_str}.json"

            with open(filename, "w") as f:
                json.dump(results, f, indent=2, default=str)

            self.logger.debug(f"Results saved to {filename}")

        except Exception as e:
            self.logger.error(f"Failed to store analysis results: {e}")

    async def continuous_monitoring(
        self, duration_minutes: int = 60, analysis_interval_seconds: int = 120
    ):
        """
        Run continuous crowd monitoring using hybrid analysis.

        Args:
            duration_minutes: Total monitoring duration
            analysis_interval_seconds: Time between analysis cycles
        """

        self.running = True
        start_time = datetime.now()
        end_time = start_time + timedelta(minutes=duration_minutes)

        self.logger.info(f"🚀 Starting hybrid continuous monitoring")
        self.logger.info(f"📅 Duration: {duration_minutes} minutes")
        self.logger.info(f"⏱️  Analysis interval: {analysis_interval_seconds} seconds")
        self.logger.info(f"🏁 End time: {end_time.strftime('%H:%M:%S')}")

        # Establish cellular baseline if RTL-SDR is available
        if self.cellular_enabled:
            self.logger.info("🔧 Establishing cellular baseline...")
            baseline = self.cellular_analyzer.establish_baseline(duration_minutes=3)
            if baseline:
                self.logger.info("✅ Cellular baseline established")
            else:
                self.logger.warning("⚠️ Cellular baseline establishment failed")

        cycle_count = 0
        successful_cycles = 0

        try:
            while self.running and datetime.now() < end_time:
                cycle_count += 1

                time_remaining = (end_time - datetime.now()).total_seconds() / 60

                print(f"\n🔄 HYBRID ANALYSIS CYCLE {cycle_count}")
                print(
                    f"⏰ {datetime.now().strftime('%H:%M:%S')} - Time remaining: {time_remaining:.1f} minutes"
                )

                # Perform hybrid analysis
                result = await self.perform_hybrid_analysis()

                if result:
                    successful_cycles += 1

                # Wait for next cycle
                if datetime.now() < end_time and self.running:
                    self.logger.info(
                        f"⏳ Waiting {analysis_interval_seconds}s until next analysis..."
                    )

                    for _ in range(analysis_interval_seconds):
                        if not self.running:
                            break
                        await asyncio.sleep(1)

        except asyncio.CancelledError:
            self.logger.info("Monitoring cancelled by user")
        except Exception as e:
            self.logger.error(f"Monitoring error: {e}")
        finally:
            self.running = False

        # Generate final summary
        await self._generate_monitoring_summary(cycle_count, successful_cycles)

    async def _generate_monitoring_summary(
        self, total_cycles: int, successful_cycles: int
    ):
        """Generate comprehensive summary of monitoring session"""

        self.logger.info(f"\n{'='*80}")
        self.logger.info("📋 HYBRID MONITORING SESSION SUMMARY")
        self.logger.info(f"{'='*80}")

        self.logger.info(f"Session ID: {self.session_id}")
        self.logger.info(f"Total Analysis Cycles: {total_cycles}")
        self.logger.info(f"Successful Cycles: {successful_cycles}")
        self.logger.info(f"Success Rate: {successful_cycles/max(total_cycles,1):.1%}")

        if self.analysis_results:
            # Extract crowd estimates
            crowd_estimates = []
            cellular_estimates = []
            wireless_estimates = []

            for result in self.analysis_results:
                hybrid_est = result.get("hybrid_crowd_estimate", {})
                if hybrid_est.get("estimated_people", 0) > 0:
                    crowd_estimates.append(hybrid_est["estimated_people"])

                cellular_result = result.get("cellular_results", {})
                if cellular_result.get("estimated_devices", 0) > 0:
                    cellular_estimates.append(cellular_result["estimated_devices"])

                wireless_result = result.get("wireless_results", {})
                if wireless_result.get("total_devices", 0) > 0:
                    wireless_estimates.append(wireless_result["total_devices"])

            if crowd_estimates:
                import numpy as np

                self.logger.info(f"\n📊 CROWD ANALYSIS STATISTICS:")
                self.logger.info(
                    f"Average Crowd Size: {np.mean(crowd_estimates):.1f} people"
                )
                self.logger.info(f"Peak Crowd Size: {max(crowd_estimates)} people")
                self.logger.info(f"Minimum Crowd Size: {min(crowd_estimates)} people")
                self.logger.info(f"Standard Deviation: {np.std(crowd_estimates):.1f}")

                # Method effectiveness
                if cellular_estimates and wireless_estimates:
                    self.logger.info(f"\n🔬 METHOD COMPARISON:")
                    self.logger.info(
                        f"Average Cellular Devices: {np.mean(cellular_estimates):.1f}"
                    )
                    self.logger.info(
                        f"Average Wireless Devices: {np.mean(wireless_estimates):.1f}"
                    )

                    # Correlation between methods
                    if len(cellular_estimates) == len(wireless_estimates):
                        correlation = np.corrcoef(
                            cellular_estimates, wireless_estimates
                        )[0, 1]
                        self.logger.info(f"Method Correlation: {correlation:.3f}")

                        if correlation > 0.7:
                            self.logger.info(
                                "✅ Strong correlation - methods agree well"
                            )
                        elif correlation > 0.4:
                            self.logger.info("⚠️ Moderate correlation - some agreement")
                        else:
                            self.logger.info("❌ Low correlation - methods disagree")

                # Performance analysis
                performance_data = [
                    r.get("performance_metrics", {}) for r in self.analysis_results
                ]
                analysis_times = [
                    p.get("total_analysis_duration", 0) for p in performance_data if p
                ]

                if analysis_times:
                    self.logger.info(f"\n⚡ PERFORMANCE ANALYSIS:")
                    self.logger.info(
                        f"Average Analysis Time: {np.mean(analysis_times):.1f}s"
                    )
                    self.logger.info(f"Fastest Analysis: {min(analysis_times):.1f}s")
                    self.logger.info(f"Slowest Analysis: {max(analysis_times):.1f}s")

            # Save comprehensive summary
            summary = {
                "session_id": self.session_id,
                "monitoring_period": {
                    "start_time": self.analysis_results[0]["timestamp"].isoformat(),
                    "end_time": self.analysis_results[-1]["timestamp"].isoformat(),
                    "duration_minutes": (
                        self.analysis_results[-1]["timestamp"]
                        - self.analysis_results[0]["timestamp"]
                    ).total_seconds()
                    / 60,
                },
                "cycle_statistics": {
                    "total_cycles": total_cycles,
                    "successful_cycles": successful_cycles,
                    "success_rate": successful_cycles / max(total_cycles, 1),
                },
                "crowd_analysis_summary": {
                    "crowd_estimates": crowd_estimates,
                    "cellular_device_counts": cellular_estimates,
                    "wireless_device_counts": wireless_estimates,
                },
                "system_capabilities": {
                    "cellular_detection": self.cellular_enabled,
                    "wireless_scanning": self.wireless_enabled,
                    "hybrid_fusion": self.cellular_enabled and self.wireless_enabled,
                },
                "performance_summary": {
                    "analysis_times": analysis_times,
                    "average_cycle_time": np.mean(analysis_times)
                    if analysis_times
                    else 0,
                },
            }

            # Save summary
            try:
                import os

                os.makedirs("../data/session_summaries", exist_ok=True)

                summary_file = (
                    f"../data/session_summaries/hybrid_summary_{self.session_id}.json"
                )
                with open(summary_file, "w") as f:
                    json.dump(summary, f, indent=2, default=str)

                self.logger.info(f"💾 Session summary saved: {summary_file}")

            except Exception as e:
                self.logger.error(f"Failed to save session summary: {e}")

        self.logger.info(f"{'='*80}")

    def shutdown(self):
        """Gracefully shutdown the hybrid system"""

        self.logger.info("🛑 Shutting down hybrid crowd analysis system...")
        self.running = False

        try:
            if self.rtl_sdr:
                self.rtl_sdr.close()
                self.logger.info("✅ RTL-SDR closed")

            if self.db_connection:
                self.db_connection.close()
                self.logger.info("✅ Database connection closed")

            self.logger.info("✅ Hybrid system shutdown complete")

        except Exception as e:
            self.logger.error(f"Error during shutdown: {e}")


# Signal handlers and main function
import signal

current_analyzer = None


def signal_handler(signum, frame):
    """Handle shutdown signals gracefully"""
    if current_analyzer:
        print("\n🛑 Received shutdown signal, stopping analysis...")
        current_analyzer.shutdown()


async def main():
    """Main application entry point"""

    import argparse

    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Hybrid RTL-SDR + Pi 5 Crowd Analysis System"
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=30,
        help="Monitoring duration in minutes (default: 30)",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=120,
        help="Seconds between analyses (default: 120)",
    )
    parser.add_argument(
        "--cellular-only",
        action="store_true",
        help="Use only RTL-SDR cellular detection",
    )
    parser.add_argument(
        "--wireless-only", action="store_true", help="Use only Pi 5 wireless scanning"
    )
    parser.add_argument(
        "--baseline-duration",
        type=int,
        default=3,
        help="Cellular baseline duration in minutes (default: 3)",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    # Validate arguments
    if args.cellular_only and args.wireless_only:
        print("❌ Cannot specify both --cellular-only and --wireless-only")
        return

    # Build configuration
    config = {
        "verbose": args.verbose,
        "database_path": "../data/hybrid_crowd_analysis.db",
        "cellular_enabled": not args.wireless_only,
        "wireless_enabled": not args.cellular_only,
        "baseline_duration": args.baseline_duration,
    }

    # Set up signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    global current_analyzer

    try:
        print("🚀 Hybrid RTL-SDR + Pi 5 Crowd Analysis System")
        print("=" * 60)
        print("This system combines:")
        print("📡 RTL-SDR cellular detection (700-1766 MHz)")
        print("📱 Pi 5 native WiFi and Bluetooth scanning")
        print("🧠 Advanced statistical fusion algorithms")
        print("=" * 60)

        current_analyzer = HybridCrowdAnalyzer(config)

        # Initialize system
        if not await current_analyzer.initialize_system():
            print("❌ System initialization failed")
            return

        print(
            f"\n✅ System ready! Starting {args.duration} minute monitoring session..."
        )
        print(f"⏱️  Analysis every {args.interval} seconds")
        print("Press Ctrl+C to stop early\n")

        # Run monitoring
        await current_analyzer.continuous_monitoring(
            duration_minutes=args.duration, analysis_interval_seconds=args.interval
        )

        print("\n✅ Monitoring session complete!")

    except KeyboardInterrupt:
        print("\n🛑 Monitoring interrupted by user")
    except Exception as e:
        print(f"❌ System error: {e}")
        import logging

        logging.exception("System error details:")
    finally:
        if current_analyzer:
            current_analyzer.shutdown()


if __name__ == "__main__":
    # Import numpy for statistics
    import numpy as np

    # Run the main async function
    asyncio.run(main())
