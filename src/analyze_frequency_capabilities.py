#!/usr/bin/env python3
"""
RTL-SDR Frequency Capability Analyzer
====================================

This script analyzes what types of signals your RTL-SDR can detect
within its 24-1766 MHz frequency range and maps them to potential
crowd analysis applications.
"""

def analyze_rtl_sdr_capabilities():
    """
    Analyze what crowd-relevant signals can be detected in 24-1766 MHz range.
    
    This function maps your RTL-SDR's frequency limitations to actual
    crowd detection opportunities, showing you exactly what signals
    are available for analysis.
    """
    
    print("🔍 RTL-SDR Frequency Range Analysis (24-1766 MHz)")
    print("="*60)
    
    # Define signal types within your RTL-SDR's range
    detectable_signals = {
        "FM Radio": {
            "frequency_range": "88-108 MHz",
            "crowd_relevance": "Low - mostly entertainment, but can indicate populated areas",
            "detection_difficulty": "Easy - strong signals",
            "useful_for": "Background activity indication"
        },
        
        "VHF Communications": {
            "frequency_range": "144-174 MHz", 
            "crowd_relevance": "Medium - emergency services, event coordination",
            "detection_difficulty": "Medium - varies by activity",
            "useful_for": "Event detection, emergency response activity"
        },
        
        "UHF Communications": {
            "frequency_range": "420-450 MHz",
            "crowd_relevance": "Medium - amateur radio, some commercial use", 
            "detection_difficulty": "Medium - sporadic transmissions",
            "useful_for": "Communication activity indication"
        },
        
        "Cellular GSM 850": {
            "frequency_range": "824-894 MHz",
            "crowd_relevance": "HIGH - direct mobile phone activity",
            "detection_difficulty": "Hard - low power, complex protocols",
            "useful_for": "Direct crowd counting via phone detection"
        },
        
        "Cellular GSM 900": {
            "frequency_range": "880-960 MHz", 
            "crowd_relevance": "HIGH - direct mobile phone activity",
            "detection_difficulty": "Hard - low power, complex protocols", 
            "useful_for": "Direct crowd counting via phone detection"
        },
        
        "Cellular DCS 1800": {
            "frequency_range": "1710-1766 MHz (partial coverage)",
            "crowd_relevance": "HIGH - direct mobile phone activity",
            "detection_difficulty": "Hard - edge of your RTL-SDR range",
            "useful_for": "Additional phone detection data"
        },
        
        "ISM Band Devices": {
            "frequency_range": "433 MHz, 868 MHz, 915 MHz",
            "crowd_relevance": "Medium - IoT devices, car remotes, sensors",
            "detection_difficulty": "Easy to Medium - varies by device type",
            "useful_for": "Environmental activity, parking sensors, smart devices"
        }
    }
    
    print("📊 Signal Types Available for Crowd Analysis:")
    print()
    
    for signal_type, details in detectable_signals.items():
        print(f"🎯 {signal_type}")
        print(f"   Frequency: {details['frequency_range']}")
        print(f"   Relevance: {details['crowd_relevance']}")  
        print(f"   Detection: {details['detection_difficulty']}")
        print(f"   Use Case: {details['useful_for']}")
        print()
    
    # Provide strategic recommendations
    print("📋 Strategic Recommendations:")
    print()
    print("🥇 PRIMARY TARGET: Cellular GSM bands (850/900 MHz)")
    print("   - Most direct indication of human presence")
    print("   - Phones constantly communicate with cell towers") 
    print("   - Can detect phones up to 1-2 km away")
    print()
    print("🥈 SECONDARY TARGET: ISM band activity (433/868/915 MHz)")
    print("   - IoT devices, smart home equipment, car systems")
    print("   - Indicates populated areas and human activity")
    print("   - Easier to detect than cellular signals")
    print()
    print("🥉 SUPPORTING DATA: VHF/UHF communications")
    print("   - Event coordination, emergency services")
    print("   - Provides context about area activity level")
    print("   - Can indicate special events or incidents")

if __name__ == "__main__":
    analyze_rtl_sdr_capabilities()