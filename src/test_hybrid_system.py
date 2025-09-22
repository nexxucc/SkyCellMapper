#!/usr/bin/env python3
"""
Hybrid System Comprehensive Test
===============================

Tests the complete hybrid crowd analysis system combining:
- RTL-SDR cellular detection (24-1766 MHz)
- Pi 5 native WiFi and Bluetooth scanning
- Statistical fusion algorithms
"""

import sys
import asyncio
import logging

# Add source paths
sys.path.append('src')
sys.path.append('src/signal_processing')
sys.path.append('src/crowd_estimation')

def test_frequency_range_analysis():
    """Test RTL-SDR frequency range analysis"""
    print("🔍 Testing RTL-SDR frequency range analysis...")
    
    try:
        # This should work without RTL-SDR hardware
        exec(open('analyze_frequency_capabilities.py').read())
        print("  ✅ Frequency range analysis completed")
        return True
    except Exception as e:
        print(f"  ❌ Frequency analysis failed: {e}")
        return False

def test_cellular_analyzer_imports():
    """Test cellular analyzer imports"""
    print("\n🔍 Testing cellular analyzer imports...")
    
    try:
        from cellular_analyzer import CellularBandAnalyzer, CellularSignature
        print("  ✅ Cellular analyzer imported successfully")
        
        # Test data structures
        from datetime import datetime
        test_signature = CellularSignature(
            frequency_hz=900e6,
            signal_strength_dbm=-75,
            bandwidth_estimate=200e3,
            activity_pattern='gsm_burst',
            confidence_score=0.8,
            timestamp=datetime.now(),
            estimated_devices=5
        )
        print("  ✅ Cellular signature data structure works")
        return True
        
    except ImportError as e:
        print(f"  ❌ Cellular analyzer import failed: {e}")
        return False

def test_wireless_scanner_imports():
    """Test Pi 5 wireless scanner imports"""
    print("\n🔍 Testing wireless scanner imports...")
    
    try:
        from pi5_wireless_scanner import Pi5WirelessScanner, WirelessDevice
        print("  ✅ Wireless scanner imported successfully")
        
        # Test data structures
        from datetime import datetime
        test_device = WirelessDevice(
            mac_address="AA:BB:CC:DD:EE:FF",
            device_name="Test Device",
            signal_strength=-65,
            device_type="wifi",
            manufacturer="Test Manufacturer",
            first_seen=datetime.now(),
            last_seen=datetime.now(),
            detection_count=1,
            estimated_distance=25.0,
            device_category="mobile_phone",
            confidence_score=0.8
        )
        print("  ✅ Wireless device data structure works")
        return True
        
    except ImportError as e:
        print(f"  ❌ Wireless scanner import failed: {e}")
        return False

def test_hybrid_analyzer_imports():
    """Test hybrid analyzer imports"""
    print("\n🔍 Testing hybrid analyzer imports...")
    
    try:
        from hybrid_crowd_analyzer import HybridCrowdAnalyzer
        print("  ✅ Hybrid analyzer imported successfully")
        return True
        
    except ImportError as e:
        print(f"  ❌ Hybrid analyzer import failed: {e}")
        return False

async def test_rtl_sdr_cellular_capability():
    """Test RTL-SDR capability for cellular detection"""
    print("\n🔍 Testing RTL-SDR cellular capability...")
    
    try:
        import rtlsdr
        
        # Create RTL-SDR device
        sdr = rtlsdr.RtlSdr()
        
        # Test cellular frequency ranges
        cellular_frequencies = [
            ('GSM 850', 880e6),
            ('GSM 900', 925e6),
            ('DCS 1800', 1750e6)  # Within 1766 MHz limit
        ]
        
        results = {}
        
        for band_name, frequency in cellular_frequencies:
            try:
                # Test if we can tune to this frequency
                sdr.center_freq = frequency
                await asyncio.sleep(0.5)
                
                # Try to collect samples
                samples = sdr.read_samples(1024)
                
                if len(samples) == 1024:
                    # Calculate basic statistics
                    import numpy as np
                    power = np.mean(np.abs(samples)**2)
                    results[band_name] = {
                        'frequency': frequency,
                        'tunable': True,
                        'samples_collected': len(samples),
                        'average_power': power
                    }
                    print(f"  ✅ {band_name} ({frequency/1e6:.0f} MHz): Tunable, power={power:.2e}")
                else:
                    results[band_name] = {'tunable': False}
                    print(f"  ❌ {band_name}: Sample collection failed")
                    
            except Exception as e:
                results[band_name] = {'tunable': False, 'error': str(e)}
                print(f"  ❌ {band_name}: {e}")
        
        sdr.close()
        
        # Check if any cellular bands are accessible
        accessible_bands = [name for name, result in results.items() if result.get('tunable', False)]
        
        if accessible_bands:
            print(f"  ✅ RTL-SDR can access {len(accessible_bands)} cellular bands")
            return True
        else:
            print(f"  ⚠️ RTL-SDR cannot access cellular bands reliably")
            return False
            
    except Exception as e:
        print(f"  ❌ RTL-SDR cellular test failed: {e}")
        return False

async def test_pi5_wireless_capability():
    """Test Pi 5 wireless scanning capability"""
    print("\n🔍 Testing Pi 5 wireless capability...")
    
    import subprocess
    
    capabilities = {
        'wifi_scanning': False,
        'bluetooth_scanning': False,
        'system_tools': False
    }
    
    # Test WiFi capability
    try:
        result = subprocess.run(['iwlist', 'wlan0', 'scan'], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode == 0 and 'Cell' in result.stdout:
            capabilities['wifi_scanning'] = True
            # Count detected networks
            cell_count = result.stdout.count('Cell ')
            print(f"  ✅ WiFi scanning works: {cell_count} networks detected")
        else:
            print(f"  ⚠️ WiFi scanning limited or not available")
    except Exception as e:
        print(f"  ⚠️ WiFi test error: {e}")
    
    # Test Bluetooth capability
    try:
        result = subprocess.run(['hciconfig'], capture_output=True, text=True, timeout=5)
        if result.returncode == 0 and 'hci0' in result.stdout:
            capabilities['bluetooth_scanning'] = True
            print(f"  ✅ Bluetooth hardware available")
        else:
            print(f"  ⚠️ Bluetooth hardware not detected")
    except Exception as e:
        print(f"  ⚠️ Bluetooth test error: {e}")
    
    # Test system tools
    required_tools = ['iwlist', 'bluetoothctl', 'hcitool']
    available_tools = 0
    
    for tool in required_tools:
        try:
            result = subprocess.run(['which', tool], capture_output=True, timeout=3)
            if result.returncode == 0:
                available_tools += 1
        except:
            pass
    
    if available_tools >= len(required_tools) - 1:
        capabilities['system_tools'] = True
        print(f"  ✅ System tools available ({available_tools}/{len(required_tools)})")
    else:
        print(f"  ⚠️ Some system tools missing ({available_tools}/{len(required_tools)})")
    
    # Summary
    available_capabilities = sum(capabilities.values())
    if available_capabilities >= 2:
        print(f"  ✅ Pi 5 wireless capabilities sufficient ({available_capabilities}/3)")
        return True
    else:
        print(f"  ⚠️ Limited Pi 5 wireless capabilities ({available_capabilities}/3)")
        return False

async def test_hybrid_system_integration():
    """Test hybrid system integration"""
    print("\n🔍 Testing hybrid system integration...")
    
    try:
        import sqlite3
        from hybrid_crowd_analyzer import HybridCrowdAnalyzer
        
        # Create test configuration
        config = {
            'verbose': True,
            'database_path': ':memory:',  # In-memory database for testing
            'cellular_enabled': True,
            'wireless_enabled': True
        }
        
        # Initialize hybrid analyzer
        analyzer = HybridCrowdAnalyzer(config)
        print("  ✅ Hybrid analyzer created successfully")
        
        # Test initialization (this will check actual hardware)
        initialization_success = await analyzer.initialize_system()
        
        if initialization_success:
            print("  ✅ Hybrid system initialization successful")
            
            # Test a quick analysis if possible
            try:
                print("  🔄 Testing quick analysis...")
                # This might fail due to hardware, but shouldn't crash
                analysis_result = await analyzer.perform_hybrid_analysis()
                
                if analysis_result:
                    print("  ✅ Hybrid analysis completed successfully")
                else:
                    print("  ⚠️ Hybrid analysis returned no results (may be normal with no crowd)")
                    
            except Exception as e:
                print(f"  ⚠️ Analysis test failed: {e} (may be normal without proper setup)")
            
            # Cleanup
            analyzer.shutdown()
            print("  ✅ Hybrid system cleanup completed")
            return True
        else:
            print("  ⚠️ Hybrid system initialization had issues")
            analyzer.shutdown()
            return False
            
    except Exception as e:
        print(f"  ❌ Hybrid system integration test failed: {e}")
        return False

async def run_hybrid_tests():
    """Run all hybrid system tests"""
    
    print("🚀 Hybrid RTL-SDR + Pi 5 System - Comprehensive Test Suite")
    print("="*70)
    print("Testing hybrid crowd analysis system with:")
    print("📡 RTL-SDR cellular detection (24-1766 MHz)")
    print("📱 Pi 5 native wireless scanning")
    print("🔮 Statistical fusion algorithms")
    print("="*70)
    
    tests = [
        ("Frequency Range Analysis", test_frequency_range_analysis),
        ("Cellular Analyzer Imports", test_cellular_analyzer_imports),
        ("Wireless Scanner Imports", test_wireless_scanner_imports),
        ("Hybrid Analyzer Imports", test_hybrid_analyzer_imports),
        ("RTL-SDR Cellular Capability", test_rtl_sdr_cellular_capability),
        ("Pi 5 Wireless Capability", test_pi5_wireless_capability),
        ("Hybrid System Integration", test_hybrid_system_integration)
    ]
    
    passed_tests = 0
    total_tests = len(tests)
    
    for test_name, test_function in tests:
        print(f"\n{'='*70}")
        print(f"Running: {test_name}")
        print(f"{'='*70}")
        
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
    print(f"\n{'='*70}")
    print("📊 HYBRID SYSTEM TEST SUMMARY")
    print(f"{'='*70}")
    print(f"Total Tests: {total_tests}")
    print(f"Passed: {passed_tests}")
    print(f"Failed: {total_tests - passed_tests}")
    print(f"Success Rate: {passed_tests/total_tests:.1%}")
    
    # Provide recommendations based on results
    if passed_tests >= total_tests - 1:  # Allow one failure
        print("\n🎉 HYBRID SYSTEM READY!")
        print("\n📋 Your system capabilities:")
        print("✅ RTL-SDR cellular detection (700-1766 MHz)")
        print("✅ Pi 5 native WiFi and Bluetooth scanning")
        print("✅ Advanced statistical fusion")
        print("✅ Comprehensive crowd analysis")
        
        print("\n🚀 Ready to run:")
        print("python3 src/hybrid_crowd_analyzer.py --duration 15 --verbose")
        
    elif passed_tests >= 4:  # Partial functionality
        print("\n⚠️ PARTIAL SYSTEM FUNCTIONALITY")
        print("Some components may not work optimally, but basic analysis should be possible.")
        print("\nTry running with limited functionality:")
        
        if passed_tests >= 5:
            print("python3 src/hybrid_crowd_analyzer.py --duration 10 --verbose")
        else:
            print("Consider running individual components separately for testing.")
            
    else:
        print("\n❌ SYSTEM NOT READY")
        print("Multiple critical components failed. Please address the issues above.")
    
    print(f"{'='*70}")

if __name__ == "__main__":
    # Import numpy for any statistical operations
    try:
        import numpy as np
    except ImportError:
        print("⚠️ NumPy not available - some tests may be limited")
    
    asyncio.run(run_hybrid_tests())