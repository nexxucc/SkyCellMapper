#!/usr/bin/env python3
"""
Comprehensive System Test for RTL-SDR Crowd Analysis
===================================================

This script tests all components of the crowd analysis system to ensure
they're working correctly before running the full analysis.
"""

import sys
import asyncio
import logging

# Add source paths
sys.path.append('src')
sys.path.append('src/signal_processing')
sys.path.append('src/crowd_estimation')

def test_imports():
    """Test that all required modules can be imported"""
    print("🔍 Testing module imports...")
    
    try:
        import rtlsdr
        print("  ✅ pyrtlsdr imported successfully")
    except ImportError as e:
        print(f"  ❌ pyrtlsdr import failed: {e}")
        return False
    
    try:
        import numpy as np
        import scipy
        print("  ✅ NumPy and SciPy imported successfully")
    except ImportError as e:
        print(f"  ❌ NumPy/SciPy import failed: {e}")
        return False
    
    try:
        from rtl_sdr_analyzer import RTLSDRSignalAnalyzer
        print("  ✅ RTL-SDR analyzer imported successfully")
    except ImportError as e:
        print(f"  ❌ RTL-SDR analyzer import failed: {e}")
        return False
    
    try:
        from device_classifier import DeviceClassifier
        print("  ✅ Device classifier imported successfully")
    except ImportError as e:
        print(f"  ❌ Device classifier import failed: {e}")
        return False
    
    try:
        from crowd_estimator import CrowdEstimator
        print("  ✅ Crowd estimator imported successfully")
    except ImportError as e:
        print(f"  ❌ Crowd estimator import failed: {e}")
        return False
    
    return True

def test_rtl_sdr_connection():
    """Test RTL-SDR device connection and basic functionality"""
    print("\n🔍 Testing RTL-SDR connection...")
    
    try:
        import rtlsdr
        
        # Try to create RTL-SDR object
        sdr = rtlsdr.RtlSdr()
        print("  ✅ RTL-SDR device created successfully")
        
        # Test basic configuration
        sdr.sample_rate = 2.048e6
        sdr.center_freq = 100e6
        sdr.gain = 'auto'
        print("  ✅ RTL-SDR configured successfully")
        
        # Test sample collection
        samples = sdr.read_samples(1024)
        print(f"  ✅ Collected {len(samples)} samples successfully")
        
        # Test power calculation
        power = sum(abs(sample)**2 for sample in samples)
        print(f"  ✅ Signal power calculated: {power:.2e}")
        
        sdr.close()
        print("  ✅ RTL-SDR closed successfully")
        
        return True
        
    except Exception as e:
        print(f"  ❌ RTL-SDR test failed: {e}")
        return False

async def test_signal_analyzer():
    """Test the signal analyzer component"""
    print("\n🔍 Testing signal analyzer...")
    
    try:
        from rtl_sdr_analyzer import RTLSDRSignalAnalyzer
        
        analyzer = RTLSDRSignalAnalyzer()
        print("  ✅ Signal analyzer created")
        
        if analyzer.initialize_rtl_sdr():
            print("  ✅ RTL-SDR initialized in analyzer")
            
            # Test power spectrum calculation
            analyzer.sdr.center_freq = 100e6
            await asyncio.sleep(0.5)
            
            samples = analyzer.sdr.read_samples(8192)
            frequencies, power_spectrum = analyzer.calculate_power_spectrum(samples, 100e6)
            
            print(f"  ✅ Power spectrum calculated: {len(power_spectrum)} points")
            
            # Test peak detection
            peaks = analyzer.detect_signal_peaks(frequencies, power_spectrum, -80)
            print(f"  ✅ Peak detection: found {len(peaks)} peaks")
            
            analyzer.sdr.close()
            print("  ✅ Signal analyzer test completed")
            return True
        else:
            print("  ❌ Failed to initialize RTL-SDR in analyzer")
            return False
            
    except Exception as e:
        print(f"  ❌ Signal analyzer test failed: {e}")
        return False

def test_device_classifier():
    """Test the device classification component"""
    print("\n🔍 Testing device classifier...")
    
    try:
        from device_classifier import DeviceClassifier
        
        classifier = DeviceClassifier()
        print("  ✅ Device classifier created")
        
        # Test classification with sample signal
        test_signal = {
            'frequency': 2.437e9,  # WiFi frequency
            'power_dbm': -65,
            'bandwidth': 20e6,
            'peak_to_average': 5.0,
            'spectral_centroid': 2.437e9,
            'confidence': 0.8
        }
        
        device_type, confidence = classifier.classify_signal(test_signal)
        print(f"  ✅ Test signal classified as: {device_type} (confidence: {confidence:.3f})")
        
        # Test device profile updates
        classifier.update_device_profile("test_device", test_signal, device_type, confidence)
        print("  ✅ Device profile updated")
        
        # Test statistics
        stats = classifier.get_device_statistics()
        print(f"  ✅ Statistics generated: {stats['total_devices']} devices tracked")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Device classifier test failed: {e}")
        return False

def test_crowd_estimator():
    """Test the crowd estimation component"""
    print("\n🔍 Testing crowd estimator...")
    
    try:
        import sqlite3
        from crowd_estimator import CrowdEstimator
        
        # Create test database
        db_connection = sqlite3.connect(':memory:')
        estimator = CrowdEstimator(db_connection)
        print("  ✅ Crowd estimator created")
        
        # Test crowd estimation with sample device counts
        test_device_counts = {
            'mobile_phone_wifi': 5,
            'mobile_phone_bluetooth': 2,
            'wifi_access_point': 1
        }
        
        crowd_estimate = estimator.estimate_crowd_size(test_device_counts)
        
        print(f"  ✅ Crowd estimate: {crowd_estimate.estimated_people} people")
        print(f"  ✅ Confidence: {crowd_estimate.confidence_score:.3f}")
        print(f"  ✅ Range: {crowd_estimate.confidence_interval_low}-{crowd_estimate.confidence_interval_high}")
        
        db_connection.close()
        return True
        
    except Exception as e:
        print(f"  ❌ Crowd estimator test failed: {e}")
        return False

def test_database_setup():
    """Test database creation and basic operations"""
    print("\n🔍 Testing database setup...")
    
    try:
        import sqlite3
        import os
        
        # Create data directory
        os.makedirs('../data', exist_ok=True)
        
        # Test database creation
        db_path = '../data/test_crowd_analysis.db'
        conn = sqlite3.connect(db_path)
        
        # Test table creation
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS test_table (
                id INTEGER PRIMARY KEY,
                timestamp TEXT,
                data TEXT
            )
        ''')
        
        # Test data insertion
        cursor.execute("INSERT INTO test_table (timestamp, data) VALUES (?, ?)",
                      ("2024-01-01 12:00:00", "test data"))
        
        # Test data retrieval
        cursor.execute("SELECT * FROM test_table")
        results = cursor.fetchall()
        
        conn.close()
        
        # Clean up test database
        os.remove(db_path)
        
        print(f"  ✅ Database operations successful: {len(results)} records")
        return True
        
    except Exception as e:
        print(f"  ❌ Database test failed: {e}")
        return False

async def run_all_tests():
    """Run all system tests"""
    print("🚀 RTL-SDR Crowd Analysis System - Comprehensive Test Suite")
    print("="*60)
    
    tests = [
        ("Module Imports", test_imports),
        ("RTL-SDR Connection", test_rtl_sdr_connection),
        ("Signal Analyzer", test_signal_analyzer),
        ("Device Classifier", test_device_classifier),  
        ("Crowd Estimator", test_crowd_estimator),
        ("Database Setup", test_database_setup)
    ]
    
    passed_tests = 0
    total_tests = len(tests)
    
    for test_name, test_function in tests:
        print(f"\n{'='*60}")
        print(f"Running: {test_name}")
        print(f"{'='*60}")
        
        try:
            if asyncio.iscoroutinefunction(test_function):
                result = await test_function()
            else:
                result = test_function()
            
            if result:
                passed_tests += 1
                print(f"✅ {test_name}: PASSED")
            else:
                print(f"❌ {test_name}: FAILED")
                
        except Exception as e:
            print(f"❌ {test_name}: ERROR - {e}")
    
    # Final summary
    print(f"\n{'='*60}")
    print("📊 TEST SUMMARY")
    print(f"{'='*60}")
    print(f"Total Tests: {total_tests}")
    print(f"Passed: {passed_tests}")
    print(f"Failed: {total_tests - passed_tests}")
    print(f"Success Rate: {passed_tests/total_tests:.1%}")
    
    if passed_tests == total_tests:
        print("\n🎉 ALL TESTS PASSED! Your system is ready for crowd analysis.")
        print("\nNext steps:")
        print("1. Connect your RTL-SDR device and antenna")
        print("2. Run: python3 src/crowd_analyzer_main.py --duration 10 --verbose")
        print("3. Monitor the output for crowd estimates")
    else:
        print(f"\n⚠️  {total_tests - passed_tests} test(s) failed. Please address issues before proceeding.")
    
    print(f"{'='*60}")

if __name__ == "__main__":
    asyncio.run(run_all_tests())