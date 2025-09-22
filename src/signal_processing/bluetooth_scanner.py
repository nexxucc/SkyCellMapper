#!/usr/bin/env python3
"""
Custom Bluetooth Scanner for Raspberry Pi 5
==========================================

This module provides Bluetooth device scanning capabilities using
system-level tools instead of problematic Python Bluetooth libraries.
It uses 'hcitool' and 'bluetoothctl' commands to scan for devices.
"""

import subprocess
import re
import json
import logging
import asyncio
from typing import List, Dict, Optional, Tuple
from datetime import datetime

class RaspberryPiBluetoothScanner:
    """
    Bluetooth scanner that uses system commands for device detection.
    
    This approach avoids problematic Python Bluetooth libraries by
    interfacing directly with Linux Bluetooth stack through CLI tools.
    """
    
    def __init__(self):
        self.logger = logging.getLogger('BluetoothScanner')
        self.detected_devices = {}
        
    def check_bluetooth_availability(self) -> bool:
        """Check if Bluetooth hardware and software are available"""
        try:
            # Check if hcitool is available
            result = subprocess.run(['hcitool', 'dev'], 
                                  capture_output=True, text=True, timeout=10)
            
            if result.returncode == 0 and 'hci0' in result.stdout:
                self.logger.info("✅ Bluetooth hardware detected")
                return True
            else:
                self.logger.warning("⚠️ Bluetooth hardware not detected")
                return False
                
        except (subprocess.TimeoutExpired, FileNotFoundError) as e:
            self.logger.error(f"❌ Bluetooth check failed: {e}")
            return False
    
    def enable_bluetooth_scanning(self) -> bool:
        """Enable Bluetooth scanning mode"""
        try:
            # Make sure Bluetooth is up
            subprocess.run(['sudo', 'hciconfig', 'hci0', 'up'], 
                          capture_output=True, timeout=5)
            
            # Enable scanning
            subprocess.run(['sudo', 'hciconfig', 'hci0', 'piscan'], 
                          capture_output=True, timeout=5)
            
            self.logger.info("✅ Bluetooth scanning enabled")
            return True
            
        except subprocess.TimeoutExpired:
            self.logger.error("❌ Bluetooth enable timeout")
            return False
        except Exception as e:
            self.logger.error(f"❌ Failed to enable Bluetooth: {e}")
            return False
    
    def scan_classic_bluetooth(self, scan_duration: int = 10) -> List[Dict]:
        """
        Scan for Classic Bluetooth devices using hcitool.
        
        Args:
            scan_duration: How long to scan in seconds
            
        Returns:
            List of detected device information
        """
        detected_devices = []
        
        try:
            self.logger.info(f"🔵 Starting Classic Bluetooth scan ({scan_duration}s)...")
            
            # Run hcitool scan
            result = subprocess.run([
                'timeout', str(scan_duration + 5),  # Add buffer time
                'hcitool', 'scan', '--length', str(scan_duration)
            ], capture_output=True, text=True, timeout=scan_duration + 10)
            
            if result.returncode == 0:
                # Parse hcitool output
                lines = result.stdout.strip().split('\n')[1:]  # Skip header
                
                for line in lines:
                    line = line.strip()
                    if line and '\t' in line:
                        mac_address, name = line.split('\t', 1)
                        mac_address = mac_address.strip()
                        name = name.strip() or "Unknown Device"
                        
                        # Try to get RSSI information
                        rssi = self._get_device_rssi(mac_address)
                        
                        device_info = {
                            'mac_address': mac_address,
                            'name': name,
                            'rssi': rssi,
                            'device_type': 'bluetooth_classic',
                            'scan_method': 'hcitool',
                            'timestamp': datetime.now().isoformat()
                        }
                        
                        detected_devices.append(device_info)
                        self.detected_devices[mac_address] = device_info
                
                self.logger.info(f"🔵 Classic Bluetooth scan complete: {len(detected_devices)} devices found")
            else:
                self.logger.warning(f"⚠️ hcitool scan failed: {result.stderr}")
                
        except subprocess.TimeoutExpired:
            self.logger.warning("⚠️ Bluetooth scan timed out")
        except Exception as e:
            self.logger.error(f"❌ Classic Bluetooth scan error: {e}")
        
        return detected_devices
    
    def scan_ble_devices(self, scan_duration: int = 10) -> List[Dict]:
        """
        Scan for Bluetooth Low Energy devices using bluetoothctl.
        
        Args:
            scan_duration: How long to scan in seconds
            
        Returns:
            List of detected BLE device information
        """
        detected_devices = []
        
        try:
            self.logger.info(f"🔷 Starting BLE scan ({scan_duration}s)...")
            
            # Start scanning process
            scan_process = subprocess.Popen([
                'bluetoothctl'
            ], stdin=subprocess.PIPE, stdout=subprocess.PIPE, 
               stderr=subprocess.PIPE, text=True)
            
            # Send commands to bluetoothctl
            commands = [
                'scan on\n',
                f'quit\n'  # We'll terminate after duration
            ]
            
            # Start scan
            for cmd in commands[:-1]:  # Don't send quit yet
                scan_process.stdin.write(cmd)
                scan_process.stdin.flush()
            
            # Let it scan for specified duration
            import time
            time.sleep(scan_duration)
            
            # Stop scanning
            scan_process.stdin.write('scan off\n')
            scan_process.stdin.write('quit\n')
            scan_process.stdin.flush()
            
            # Get output
            stdout, stderr = scan_process.communicate(timeout=10)
            
            # Parse bluetoothctl output for discovered devices
            lines = stdout.split('\n')
            for line in lines:
                if 'Device' in line and ('NEW' in line or 'CHG' in line):
                    # Extract MAC address and device info
                    match = re.search(r'Device ([0-9A-Fa-f:]+) (.+)', line)
                    if match:
                        mac_address = match.group(1)
                        device_name = match.group(2)
                        
                        # Try to extract RSSI if present
                        rssi_match = re.search(r'RSSI: (-?\d+)', line)
                        rssi = int(rssi_match.group(1)) if rssi_match else None
                        
                        device_info = {
                            'mac_address': mac_address,
                            'name': device_name,
                            'rssi': rssi,
                            'device_type': 'bluetooth_le',
                            'scan_method': 'bluetoothctl',
                            'timestamp': datetime.now().isoformat()
                        }
                        
                        detected_devices.append(device_info)
                        self.detected_devices[mac_address] = device_info
            
            self.logger.info(f"🔷 BLE scan complete: {len(detected_devices)} devices found")
            
        except subprocess.TimeoutExpired:
            self.logger.warning("⚠️ BLE scan timed out")
        except Exception as e:
            self.logger.error(f"❌ BLE scan error: {e}")
        
        return detected_devices
    
    def _get_device_rssi(self, mac_address: str) -> Optional[int]:
        """Try to get RSSI for a specific device"""
        try:
            # Try to get RSSI using hcitool
            result = subprocess.run([
                'hcitool', 'rssi', mac_address
            ], capture_output=True, text=True, timeout=5)
            
            if result.returncode == 0:
                # Parse RSSI from output
                match = re.search(r'RSSI return value: (-?\d+)', result.stdout)
                if match:
                    return int(match.group(1))
                    
        except Exception:
            pass  # RSSI not available for this device
        
        return None
    
    def scan_all_bluetooth(self, scan_duration: int = 15) -> List[Dict]:
        """
        Comprehensive Bluetooth scan combining Classic and BLE.
        
        Args:
            scan_duration: Total scan duration (split between Classic and BLE)
            
        Returns:
            Combined list of all detected Bluetooth devices
        """
        all_devices = []
        
        if not self.check_bluetooth_availability():
            self.logger.error("❌ Bluetooth not available, skipping scan")
            return all_devices
        
        if not self.enable_bluetooth_scanning():
            self.logger.error("❌ Could not enable Bluetooth scanning")
            return all_devices
        
        # Split scan duration between Classic and BLE
        classic_duration = scan_duration // 2
        ble_duration = scan_duration - classic_duration
        
        # Scan Classic Bluetooth
        classic_devices = self.scan_classic_bluetooth(classic_duration)
        all_devices.extend(classic_devices)
        
        # Small delay between scans
        import time
        time.sleep(2)
        
        # Scan BLE devices
        ble_devices = self.scan_ble_devices(ble_duration)
        all_devices.extend(ble_devices)
        
        # Remove duplicates (same device detected by both methods)
        unique_devices = {}
        for device in all_devices:
            mac = device['mac_address']
            if mac not in unique_devices:
                unique_devices[mac] = device
            else:
                # Keep the one with RSSI if available
                if device.get('rssi') and not unique_devices[mac].get('rssi'):
                    unique_devices[mac] = device
        
        final_devices = list(unique_devices.values())
        
        self.logger.info(f"📊 Total Bluetooth devices detected: {len(final_devices)} unique devices")
        
        return final_devices
    
    def estimate_bluetooth_crowd(self, detected_devices: List[Dict]) -> Dict:
        """
        Estimate crowd size from Bluetooth device detections.
        
        Args:
            detected_devices: List of detected Bluetooth devices
            
        Returns:
            Dictionary with crowd estimation information
        """
        
        # Filter for likely mobile devices (exclude infrastructure)
        mobile_indicators = [
            'phone', 'mobile', 'samsung', 'iphone', 'android', 
            'pixel', 'oneplus', 'xiaomi', 'huawei'
        ]
        
        infrastructure_indicators = [
            'router', 'access', 'speaker', 'tv', 'headset',
            'mouse', 'keyboard', 'printer'
        ]
        
        mobile_devices = []
        infrastructure_devices = []
        unknown_devices = []
        
        for device in detected_devices:
            device_name = device.get('name', '').lower()
            
            is_mobile = any(indicator in device_name for indicator in mobile_indicators)
            is_infrastructure = any(indicator in device_name for indicator in infrastructure_indicators)
            
            if is_mobile:
                mobile_devices.append(device)
            elif is_infrastructure:
                infrastructure_devices.append(device)
            else:
                unknown_devices.append(device)
        
        # Estimate crowd size
        # Conservative approach: only count obvious mobile devices + fraction of unknowns
        mobile_count = len(mobile_devices)
        estimated_mobile_from_unknown = len(unknown_devices) * 0.3  # 30% of unknowns might be mobile
        
        total_estimated_mobile = mobile_count + estimated_mobile_from_unknown
        
        # Account for Bluetooth penetration rate (not everyone has discoverable BT)
        bluetooth_penetration = 0.25  # 25% of people have discoverable Bluetooth
        estimated_people = total_estimated_mobile / bluetooth_penetration
        
        # Calculate confidence based on device count and classification success
        classification_success = (len(mobile_devices) + len(infrastructure_devices)) / max(len(detected_devices), 1)
        device_count_confidence = min(0.8, len(detected_devices) * 0.1)
        
        overall_confidence = (classification_success + device_count_confidence) / 2
        
        estimation_result = {
            'estimated_people': int(round(estimated_people)),
            'confidence': overall_confidence,
            'device_breakdown': {
                'mobile_devices': len(mobile_devices),
                'infrastructure_devices': len(infrastructure_devices), 
                'unknown_devices': len(unknown_devices),
                'total_devices': len(detected_devices)
            },
            'penetration_rate_used': bluetooth_penetration,
            'scan_method': 'system_commands'
        }
        
        return estimation_result
