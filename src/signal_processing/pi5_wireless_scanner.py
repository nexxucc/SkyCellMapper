#!/usr/bin/env python3
"""
Raspberry Pi 5 Native Wireless Scanner
======================================

This module leverages the Raspberry Pi 5's built-in WiFi and Bluetooth
capabilities to directly scan for and analyze nearby devices. This approach
provides much more accurate and detailed information than trying to detect
these signals with an RTL-SDR.

Key advantages of this approach:
- Direct access to device MAC addresses and names
- Accurate signal strength measurements (RSSI)
- Device type identification through manufacturer lookup
- Real-time device tracking and movement detection
- No additional hardware required

The scanner combines multiple detection methods:
1. WiFi network scanning and device detection
2. Bluetooth Classic device discovery  
3. Bluetooth Low Energy (BLE) advertising detection
4. Device classification and crowd estimation
"""

import subprocess
import re
import json
import asyncio
import logging
import sqlite3
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import time
import threading


@dataclass
class WirelessDevice:
    """
    Comprehensive representation of a detected wireless device.

    This structure contains all the information we can gather about a device
    through WiFi and Bluetooth scanning, which is much more detailed than
    what RTL-SDR passive scanning could provide.
    """

    mac_address: str  # Unique device identifier
    device_name: str  # Human-readable device name
    signal_strength: int  # RSSI in dBm
    device_type: str  # 'wifi', 'bluetooth_classic', 'bluetooth_le'
    manufacturer: str  # Device manufacturer from MAC OUI lookup
    first_seen: datetime  # When device was first detected
    last_seen: datetime  # Most recent detection
    detection_count: int  # How many times we've seen this device
    estimated_distance: float  # Estimated distance in meters
    device_category: str  # 'mobile_phone', 'infrastructure', 'iot', etc.
    confidence_score: float  # How confident we are in the classification


class Pi5WirelessScanner:
    """
    Advanced wireless scanner using Raspberry Pi 5's native capabilities.

    This scanner provides comprehensive wireless device detection by leveraging
    the Pi's built-in WiFi and Bluetooth radios. It's designed to be much more
    accurate and informative than RTL-SDR-based detection for these frequency bands.

    The scanner operates in several modes:
    - Passive WiFi scanning (detecting nearby networks and probe requests)
    - Active Bluetooth discovery (finding discoverable devices)
    - BLE advertising detection (low-energy device advertisements)
    - Long-term device tracking (building profiles of detected devices)
    """

    def __init__(self, db_connection: sqlite3.Connection):
        """
        Initialize the Pi 5 wireless scanner.

        Args:
            db_connection: Database connection for storing device data
        """

        self.logger = logging.getLogger("Pi5WirelessScanner")
        self.db_connection = db_connection

        # Device tracking storage
        self.detected_devices = {}  # mac_address -> WirelessDevice
        self.scan_history = []

        # MAC address OUI (Organizationally Unique Identifier) database
        # This helps us identify device manufacturers and types
        self.mac_oui_database = self._load_mac_oui_database()

        # Device classification patterns
        self.device_patterns = {
            "mobile_phone": [
                "iphone",
                "android",
                "samsung",
                "pixel",
                "oneplus",
                "xiaomi",
                "huawei",
                "oppo",
                "vivo",
                "realme",
                "nokia",
                "motorola",
            ],
            "laptop": ["macbook", "thinkpad", "dell", "hp", "asus", "acer", "lenovo"],
            "smart_tv": ["tv", "roku", "chromecast", "firestick", "appletv", "shield"],
            "smart_speaker": [
                "echo",
                "alexa",
                "homepod",
                "nest",
                "google home",
                "speaker",
            ],
            "wearable": ["watch", "fitbit", "garmin", "apple watch", "galaxy watch"],
            "infrastructure": [
                "router",
                "access point",
                "ap",
                "extender",
                "repeater",
                "gateway",
            ],
        }

        # Initialize database tables
        self._initialize_database_tables()

        # Check system capabilities
        self._check_system_capabilities()

        self.logger.info("Pi 5 Wireless Scanner initialized")

    def _load_mac_oui_database(self) -> Dict[str, str]:
        """
        Load MAC OUI (Organizationally Unique Identifier) database for manufacturer identification.

        The first 3 octets of a MAC address identify the manufacturer. This helps us
        classify devices more accurately by knowing who made them.
        """

        # Common mobile device manufacturers by OUI prefix
        # This is a curated subset of the most relevant manufacturers for crowd analysis
        oui_database = {
            # Apple devices
            "00:1D:4F": "Apple",
            "00:1E:C2": "Apple",
            "00:23:12": "Apple",
            "40:CB:32": "Apple",
            "8C:58:77": "Apple",
            "A4:5E:60": "Apple",
            "02:0F:B5": "Apple",
            "02:1A:C5": "Apple",
            "02:26:BB": "Apple",
            # Samsung devices
            "00:07:AB": "Samsung",
            "00:0D:AE": "Samsung",
            "8C:77:12": "Samsung",
            "E8:03:9A": "Samsung",
            "C8:5B:76": "Samsung",
            "34:23:87": "Samsung",
            # Google devices
            "F4:F5:E8": "Google",
            "C8:5B:76": "Google",
            "64:BC:0C": "Google",
            "AC:37:43": "Google",
            "F8:8F:CA": "Google",
            # LG Electronics
            "00:1C:62": "LG",
            "10:F0:05": "LG",
            "A0:07:98": "LG",
            # Sony devices
            "00:02:C7": "Sony",
            "00:1B:FB": "Sony",
            "80:D0:9B": "Sony",
            # Xiaomi devices
            "34:CE:00": "Xiaomi",
            "50:8F:4C": "Xiaomi",
            "64:09:80": "Xiaomi",
            # Huawei devices
            "00:E0:FC": "Huawei",
            "28:6E:D4": "Huawei",
            "AC:85:3D": "Huawei",
            # OnePlus devices
            "A0:C5:89": "OnePlus",
            "68:3B:78": "OnePlus",
            # Infrastructure manufacturers
            "00:50:56": "Cisco",
            "00:1F:CA": "Cisco",
            "00:26:99": "Cisco",
            "00:90:0B": "Cisco",
            "00:D0:97": "Cisco",
            "C4:0A:CB": "NETGEAR",
            "20:4E:7F": "NETGEAR",
            "44:94:FC": "NETGEAR",
            "A0:40:A0": "Apple",
            "04:15:52": "Apple",  # Apple routers
            "00:1F:5B": "Apple",
            "00:22:41": "Apple",  # Apple base stations
        }

        return oui_database

    def _initialize_database_tables(self):
        """Initialize database tables for storing wireless device data"""

        cursor = self.db_connection.cursor()

        # Table for individual device detections
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS wireless_devices (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mac_address TEXT NOT NULL,
                device_name TEXT,
                signal_strength INTEGER,
                device_type TEXT NOT NULL,
                manufacturer TEXT,
                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                detection_count INTEGER DEFAULT 1,
                estimated_distance REAL,
                device_category TEXT,
                confidence_score REAL,
                session_id TEXT,
                notes TEXT
            )
        """
        )

        # Table for scan session summaries
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS scan_sessions (
                session_id TEXT PRIMARY KEY,
                start_time TEXT NOT NULL,
                end_time TEXT,
                total_devices INTEGER,
                mobile_devices INTEGER,
                estimated_people INTEGER,
                confidence_score REAL,
                scan_method TEXT,
                notes TEXT
            )
        """
        )

        self.db_connection.commit()

    def _check_system_capabilities(self):
        """Check if the Pi 5 has the necessary wireless capabilities enabled"""

        capabilities = {
            "wifi_interface": False,
            "bluetooth_hardware": False,
            "bluetooth_service": False,
            "required_tools": False,
        }

        try:
            # Check WiFi interface
            result = subprocess.run(
                ["iwconfig"], capture_output=True, text=True, timeout=5
            )
            if "wlan0" in result.stdout or "IEEE 802.11" in result.stdout:
                capabilities["wifi_interface"] = True
                self.logger.info("✅ WiFi interface available")
            else:
                self.logger.warning("⚠️ WiFi interface not detected")

            # Check Bluetooth hardware
            result = subprocess.run(
                ["hciconfig"], capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0 and "hci0" in result.stdout:
                capabilities["bluetooth_hardware"] = True
                self.logger.info("✅ Bluetooth hardware available")
            else:
                self.logger.warning("⚠️ Bluetooth hardware not detected")

            # Check Bluetooth service
            result = subprocess.run(
                ["systemctl", "is-active", "bluetooth"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if "active" in result.stdout:
                capabilities["bluetooth_service"] = True
                self.logger.info("✅ Bluetooth service active")
            else:
                self.logger.warning("⚠️ Bluetooth service not active")

            # Check required tools
            tools_available = 0
            required_tools = ["iwlist", "bluetoothctl", "hcitool"]

            for tool in required_tools:
                result = subprocess.run(["which", tool], capture_output=True, timeout=5)
                if result.returncode == 0:
                    tools_available += 1

            if tools_available >= len(required_tools) - 1:  # Allow one missing tool
                capabilities["required_tools"] = True
                self.logger.info(
                    f"✅ Required scanning tools available ({tools_available}/{len(required_tools)})"
                )
            else:
                self.logger.warning(
                    f"⚠️ Missing scanning tools ({tools_available}/{len(required_tools)})"
                )

        except Exception as e:
            self.logger.error(f"Error checking system capabilities: {e}")

        self.system_capabilities = capabilities

        # Summary
        available_methods = sum(capabilities.values())
        total_methods = len(capabilities)

        if available_methods >= 3:
            self.logger.info(
                f"🎉 System ready for wireless scanning ({available_methods}/{total_methods} capabilities available)"
            )
        elif available_methods >= 2:
            self.logger.info(
                f"⚠️ Limited wireless scanning capabilities ({available_methods}/{total_methods} available)"
            )
        else:
            self.logger.error(
                f"❌ Insufficient wireless capabilities ({available_methods}/{total_methods} available)"
            )

    async def scan_wifi_networks(self, scan_duration: int = 10) -> List[WirelessDevice]:
        """
        Scan for WiFi networks and attempt to detect associated devices.

        This method performs comprehensive WiFi scanning to detect both access points
        and client devices. It combines network scanning with probe request monitoring
        to identify mobile devices actively searching for networks.

        Args:
            scan_duration: How long to scan for WiFi activity

        Returns:
            List of detected WiFi devices
        """

        if not self.system_capabilities.get("wifi_interface", False):
            self.logger.warning("WiFi interface not available, skipping WiFi scan")
            return []

        self.logger.info(f"📡 Starting WiFi scan ({scan_duration}s)...")
        detected_devices = []

        try:
            # Method 1: Standard network scanning
            networks = await self._scan_wifi_networks_iwlist(scan_duration // 2)
            detected_devices.extend(networks)

            # Method 2: Monitor mode scanning for probe requests (if supported)
            probe_devices = await self._monitor_wifi_probe_requests(scan_duration // 2)
            detected_devices.extend(probe_devices)

            # Remove duplicates based on MAC address
            unique_devices = {}
            for device in detected_devices:
                mac = device.mac_address
                if mac not in unique_devices:
                    unique_devices[mac] = device
                else:
                    # Keep the device with more recent/better information
                    if device.signal_strength > unique_devices[mac].signal_strength:
                        unique_devices[mac] = device

            final_devices = list(unique_devices.values())

            self.logger.info(
                f"📡 WiFi scan complete: {len(final_devices)} unique devices detected"
            )

            return final_devices

        except Exception as e:
            self.logger.error(f"WiFi scanning error: {e}")
            return []

    async def _scan_wifi_networks_iwlist(self, duration: int) -> List[WirelessDevice]:
        """Scan WiFi networks using iwlist command"""

        devices = []

        try:
            # Run iwlist scan
            process = await asyncio.create_subprocess_exec(
                "sudo",
                "timeout",
                str(duration + 5),
                "iwlist",
                "wlan0",
                "scan",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            stdout, stderr = await process.communicate()

            if process.returncode == 0:
                output = stdout.decode("utf-8", errors="ignore")
                networks = self._parse_iwlist_output(output)

                for network in networks:
                    # Classify the device
                    device_category = self._classify_device(
                        network.get("essid", ""), network["mac_address"]
                    )

                    # Estimate distance from signal strength
                    distance = self._estimate_distance_from_rssi(
                        network["signal_level"]
                    )

                    device = WirelessDevice(
                        mac_address=network["mac_address"],
                        device_name=network.get("essid", "Hidden Network"),
                        signal_strength=network["signal_level"],
                        device_type="wifi_network",
                        manufacturer=self._lookup_manufacturer(network["mac_address"]),
                        first_seen=datetime.now(),
                        last_seen=datetime.now(),
                        detection_count=1,
                        estimated_distance=distance,
                        device_category=device_category,
                        confidence_score=0.8 if device_category != "unknown" else 0.4,
                    )

                    devices.append(device)

        except Exception as e:
            self.logger.error(f"iwlist scan error: {e}")

        return devices

    def _parse_iwlist_output(self, output: str) -> List[Dict]:
        """Parse iwlist scan output into structured data"""

        networks = []
        current_network = {}

        for line in output.split("\n"):
            line = line.strip()

            # New cell detected
            if "Cell " in line and "Address:" in line:
                if current_network:
                    networks.append(current_network)
                current_network = {}

                # Extract MAC address
                match = re.search(r"Address: ([0-9A-Fa-f:]+)", line)
                if match:
                    current_network["mac_address"] = match.group(1).upper()

            # ESSID (network name)
            elif "ESSID:" in line:
                match = re.search(r'ESSID:"([^"]*)"', line)
                if match:
                    current_network["essid"] = match.group(1)

            # Signal level
            elif "Signal level=" in line:
                match = re.search(r"Signal level=(-?\d+)", line)
                if match:
                    current_network["signal_level"] = int(match.group(1))
                else:
                    # Try alternative format
                    match = re.search(r"Signal level=(-?\d+/\d+)", line)
                    if match:
                        # Convert fraction to dBm (rough approximation)
                        fraction_str = match.group(1)
                        numerator, denominator = map(int, fraction_str.split("/"))
                        # Rough conversion: assume -30 to -90 dBm range
                        current_network["signal_level"] = (
                            -90 + (numerator / denominator) * 60
                        )

            # Frequency
            elif "Frequency:" in line:
                match = re.search(r"Frequency:([0-9.]+)", line)
                if match:
                    current_network["frequency"] = float(match.group(1))

        # Don't forget the last network
        if current_network:
            networks.append(current_network)

        return networks

    async def _monitor_wifi_probe_requests(self, duration: int) -> List[WirelessDevice]:
        """
        Monitor WiFi probe requests to detect mobile devices.

        Probe requests are sent by mobile devices when they're looking for known networks.
        These can be detected even when devices aren't connected to any network.
        """

        devices = []

        try:
            # This would require monitor mode, which may not be available on all Pi 5 setups
            # For now, we'll implement a simpler approach using available tools

            self.logger.debug("WiFi probe request monitoring not implemented yet")
            # TODO: Implement monitor mode probe request detection if interface supports it

        except Exception as e:
            self.logger.error(f"Probe request monitoring error: {e}")

        return devices

    async def scan_bluetooth_devices(
        self, scan_duration: int = 15
    ) -> List[WirelessDevice]:
        """
        Comprehensive Bluetooth scanning combining Classic and Low Energy detection.

        Args:
            scan_duration: Total scan duration (split between Classic and LE)

        Returns:
            List of detected Bluetooth devices
        """

        if not (
            self.system_capabilities.get("bluetooth_hardware", False)
            and self.system_capabilities.get("bluetooth_service", False)
        ):
            self.logger.warning("Bluetooth not available, skipping Bluetooth scan")
            return []

        self.logger.info(f"🔵 Starting Bluetooth scan ({scan_duration}s)...")

        all_devices = []

        # Split scan time between Classic and LE
        classic_duration = scan_duration // 2
        le_duration = scan_duration - classic_duration

        try:
            # Scan Bluetooth Classic devices
            classic_devices = await self._scan_bluetooth_classic(classic_duration)
            all_devices.extend(classic_devices)

            # Brief pause between scans
            await asyncio.sleep(1)

            # Scan Bluetooth Low Energy devices
            le_devices = await self._scan_bluetooth_le(le_duration)
            all_devices.extend(le_devices)

            # Remove duplicates and merge information
            unique_devices = self._merge_bluetooth_detections(all_devices)

            self.logger.info(
                f"🔵 Bluetooth scan complete: {len(unique_devices)} unique devices detected"
            )

            return unique_devices

        except Exception as e:
            self.logger.error(f"Bluetooth scanning error: {e}")
            return []

    async def _scan_bluetooth_classic(self, duration: int) -> List[WirelessDevice]:
        """Scan for Bluetooth Classic devices using hcitool"""

        devices = []

        try:
            # Enable scanning
            await asyncio.create_subprocess_exec(
                "sudo",
                "hciconfig",
                "hci0",
                "up",
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )

            # Run hcitool scan
            process = await asyncio.create_subprocess_exec(
                "timeout",
                str(duration + 5),
                "hcitool",
                "scan",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            stdout, stderr = await process.communicate()

            if (
                process.returncode == 0 or process.returncode == 124
            ):  # 124 = timeout (normal)
                output = stdout.decode("utf-8", errors="ignore")

                for line in output.split("\n")[1:]:  # Skip header
                    line = line.strip()
                    if line and "\t" in line:
                        parts = line.split("\t", 1)
                        mac_address = parts[0].strip().upper()
                        device_name = (
                            parts[1].strip() if len(parts) > 1 else "Unknown Device"
                        )

                        # Try to get RSSI
                        rssi = await self._get_bluetooth_rssi(mac_address)

                        # Classify device
                        device_category = self._classify_device(
                            device_name, mac_address
                        )

                        device = WirelessDevice(
                            mac_address=mac_address,
                            device_name=device_name,
                            signal_strength=rssi
                            if rssi
                            else -70,  # Default if RSSI unavailable
                            device_type="bluetooth_classic",
                            manufacturer=self._lookup_manufacturer(mac_address),
                            first_seen=datetime.now(),
                            last_seen=datetime.now(),
                            detection_count=1,
                            estimated_distance=self._estimate_distance_from_rssi(
                                rssi if rssi else -70
                            ),
                            device_category=device_category,
                            confidence_score=0.7
                            if device_category != "unknown"
                            else 0.4,
                        )

                        devices.append(device)

        except Exception as e:
            self.logger.error(f"Bluetooth Classic scan error: {e}")

        return devices

    async def _scan_bluetooth_le(self, duration: int) -> List[WirelessDevice]:
        """Scan for Bluetooth Low Energy devices using bluetoothctl"""

        devices = []

        try:
            # Start bluetoothctl scan
            process = await asyncio.create_subprocess_exec(
                "bluetoothctl",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            # Send commands
            commands = f"scan on\n"
            process.stdin.write(commands.encode())
            await process.stdin.drain()

            # Let it scan for specified duration
            await asyncio.sleep(duration)

            # Stop scanning and quit
            stop_commands = "scan off\nquit\n"
            process.stdin.write(stop_commands.encode())
            await process.stdin.drain()

            stdout, stderr = await process.communicate()
            output = stdout.decode("utf-8", errors="ignore")

            # Parse bluetoothctl output
            for line in output.split("\n"):
                if "Device" in line and ("NEW" in line or "CHG" in line):
                    match = re.search(r"Device ([0-9A-Fa-f:]+) (.+)", line)
                    if match:
                        mac_address = match.group(1).upper()
                        device_info = match.group(2)

                        # Extract device name
                        device_name = device_info

                        # Try to extract RSSI if present
                        rssi_match = re.search(r"RSSI: (-?\d+)", line)
                        rssi = int(rssi_match.group(1)) if rssi_match else -75

                        # Classify device
                        device_category = self._classify_device(
                            device_name, mac_address
                        )

                        device = WirelessDevice(
                            mac_address=mac_address,
                            device_name=device_name,
                            signal_strength=rssi,
                            device_type="bluetooth_le",
                            manufacturer=self._lookup_manufacturer(mac_address),
                            first_seen=datetime.now(),
                            last_seen=datetime.now(),
                            detection_count=1,
                            estimated_distance=self._estimate_distance_from_rssi(rssi),
                            device_category=device_category,
                            confidence_score=0.6
                            if device_category != "unknown"
                            else 0.3,
                        )

                        devices.append(device)

        except Exception as e:
            self.logger.error(f"Bluetooth LE scan error: {e}")

        return devices

    async def _get_bluetooth_rssi(self, mac_address: str) -> Optional[int]:
        """Try to get RSSI for a specific Bluetooth device"""

        try:
            process = await asyncio.create_subprocess_exec(
                "hcitool",
                "rssi",
                mac_address,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=3)

            if process.returncode == 0:
                output = stdout.decode("utf-8")
                match = re.search(r"RSSI return value: (-?\d+)", output)
                if match:
                    return int(match.group(1))

        except (asyncio.TimeoutError, Exception):
            pass  # RSSI not available

        return None

    def _merge_bluetooth_detections(
        self, devices: List[WirelessDevice]
    ) -> List[WirelessDevice]:
        """Merge Bluetooth Classic and LE detections of the same device"""

        device_map = {}

        for device in devices:
            mac = device.mac_address

            if mac in device_map:
                # Merge information - keep the one with better RSSI or more info
                existing = device_map[mac]

                if (
                    device.signal_strength > existing.signal_strength
                    or device.device_name != "Unknown Device"
                    and existing.device_name == "Unknown Device"
                ):
                    # Update with better information
                    existing.signal_strength = max(
                        device.signal_strength, existing.signal_strength
                    )
                    if device.device_name != "Unknown Device":
                        existing.device_name = device.device_name
                    existing.device_type = (
                        f"{existing.device_type}+{device.device_type}"
                    )
                    existing.confidence_score = max(
                        device.confidence_score, existing.confidence_score
                    )
            else:
                device_map[mac] = device

        return list(device_map.values())

    def _classify_device(self, device_name: str, mac_address: str) -> str:
        """
        Classify a device based on its name and MAC address.

        This method combines multiple classification approaches:
        1. Name-based classification using known patterns
        2. Manufacturer-based classification using MAC OUI lookup
        3. MAC randomization detection (indicates modern mobile device)
        """

        device_name_lower = device_name.lower()

        # Check device name patterns
        for category, patterns in self.device_patterns.items():
            for pattern in patterns:
                if pattern in device_name_lower:
                    return category

        # Check manufacturer-based classification
        manufacturer = self._lookup_manufacturer(mac_address)
        if manufacturer:
            if manufacturer in [
                "Apple",
                "Samsung",
                "Google",
                "LG",
                "Sony",
                "Xiaomi",
                "Huawei",
                "OnePlus",
            ]:
                return "mobile_phone"
            elif manufacturer in ["Cisco", "NETGEAR"]:
                return "infrastructure"

        # Check for MAC randomization (indicates modern mobile device)
        if self._is_randomized_mac(mac_address):
            return "mobile_phone"

        return "unknown"

    def _lookup_manufacturer(self, mac_address: str) -> str:
        """Look up device manufacturer from MAC address OUI"""

        # Extract OUI (first 3 octets)
        oui = ":".join(mac_address.split(":")[:3]).upper()

        return self.mac_oui_database.get(oui, "Unknown")

    def _is_randomized_mac(self, mac_address: str) -> bool:
        """
        Detect if a MAC address is randomized.

        Randomized MACs have the locally administered bit set (2nd bit of first octet).
        This is a privacy feature in modern mobile devices.
        """

        try:
            first_octet = int(mac_address.split(":")[0], 16)
            return (first_octet & 0x02) != 0
        except:
            return False

    def _estimate_distance_from_rssi(self, rssi: int) -> float:
        """
        Estimate distance from RSSI using path loss formula.

        This is an approximation - actual distance depends on many factors
        including obstacles, interference, and device transmission power.
        """

        if rssi >= -50:
            return 1.0  # Very close
        elif rssi >= -60:
            return 5.0  # Close
        elif rssi >= -70:
            return 15.0  # Medium distance
        elif rssi >= -80:
            return 40.0  # Far
        else:
            return 100.0  # Very far

    def update_device_tracking(self, device: WirelessDevice, session_id: str):
        """Update device tracking database with new detection"""

        cursor = self.db_connection.cursor()

        # Check if device already exists in this session
        cursor.execute(
            """
            SELECT id, detection_count FROM wireless_devices 
            WHERE mac_address = ? AND session_id = ?
        """,
            (device.mac_address, session_id),
        )

        existing = cursor.fetchone()

        if existing:
            # Update existing record
            device_id, current_count = existing
            cursor.execute(
                """
                UPDATE wireless_devices 
                SET last_seen = ?, detection_count = ?, signal_strength = ?,
                    estimated_distance = ?, confidence_score = ?
                WHERE id = ?
            """,
                (
                    device.last_seen.isoformat(),
                    current_count + 1,
                    device.signal_strength,
                    device.estimated_distance,
                    device.confidence_score,
                    device_id,
                ),
            )
        else:
            # Insert new record
            cursor.execute(
                """
                INSERT INTO wireless_devices 
                (mac_address, device_name, signal_strength, device_type, manufacturer,
                 first_seen, last_seen, detection_count, estimated_distance, 
                 device_category, confidence_score, session_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    device.mac_address,
                    device.device_name,
                    device.signal_strength,
                    device.device_type,
                    device.manufacturer,
                    device.first_seen.isoformat(),
                    device.last_seen.isoformat(),
                    device.detection_count,
                    device.estimated_distance,
                    device.device_category,
                    device.confidence_score,
                    session_id,
                ),
            )

        self.db_connection.commit()

    def estimate_crowd_from_devices(self, devices: List[WirelessDevice]) -> Dict:
        """
        Estimate crowd size from detected wireless devices.

        This method applies statistical corrections to convert device counts
        into estimated people counts, accounting for:
        - Not everyone has detectable devices
        - Some people carry multiple devices
        - Device visibility varies by type and settings
        """

        device_counts = {
            "mobile_phones": 0,
            "laptops": 0,
            "infrastructure": 0,
            "wearables": 0,
            "unknown": 0,
            "total": len(devices),
        }

        high_confidence_devices = []

        for device in devices:
            category = device.device_category

            if category == "mobile_phone":
                device_counts["mobile_phones"] += 1
            elif category == "laptop":
                device_counts["laptops"] += 1
            elif category == "infrastructure":
                device_counts["infrastructure"] += 1
            elif category == "wearable":
                device_counts["wearables"] += 1
            else:
                device_counts["unknown"] += 1

            if device.confidence_score > 0.6:
                high_confidence_devices.append(device)

        # Estimate people count using multiple approaches

        # Approach 1: Mobile phone count with penetration correction
        mobile_penetration = 0.85  # 85% of people have detectable mobile devices
        mobile_estimate = device_counts["mobile_phones"] / mobile_penetration

        # Approach 2: Total personal devices (phones + laptops + wearables)
        personal_devices = (
            device_counts["mobile_phones"]
            + device_counts["laptops"] * 0.8
            + device_counts["wearables"]  # Some laptops might not represent people
            * 0.7
            + device_counts["unknown"] * 0.3  # Some wearables might be duplicates
        )  # Some unknowns might be personal devices

        personal_device_penetration = (
            0.9  # 90% of people have some detectable personal device
        )
        personal_estimate = personal_devices / personal_device_penetration

        # Take the maximum of the two approaches (conservative)
        estimated_people = int(round(max(mobile_estimate, personal_estimate)))

        # Calculate confidence based on device detection quality
        total_devices = len(devices)
        if total_devices == 0:
            confidence = 0.0
        else:
            # Confidence factors
            device_count_factor = min(
                1.0, total_devices / 10
            )  # More devices = higher confidence
            classification_factor = len(high_confidence_devices) / total_devices
            mobile_device_factor = min(
                1.0, device_counts["mobile_phones"] / max(estimated_people, 1)
            )

            confidence = (
                device_count_factor + classification_factor + mobile_device_factor
            ) / 3

        result = {
            "estimated_people": estimated_people,
            "confidence": confidence,
            "device_breakdown": device_counts,
            "detection_method": "native_wireless_scanning",
            "high_confidence_devices": len(high_confidence_devices),
            "penetration_rates": {
                "mobile_device": mobile_penetration,
                "personal_device": personal_device_penetration,
            },
        }

        return result

    async def comprehensive_wireless_scan(
        self, scan_duration: int = 30, session_id: str = None
    ) -> Dict:
        """
        Perform comprehensive wireless scanning combining WiFi and Bluetooth detection.

        Args:
            scan_duration: Total scan duration (split between WiFi and Bluetooth)
            session_id: Unique identifier for this scanning session

        Returns:
            Dictionary containing comprehensive scan results and crowd estimation
        """

        if session_id is None:
            session_id = f"scan_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        self.logger.info(
            f"🚀 Starting comprehensive wireless scan (Session: {session_id})"
        )

        all_detected_devices = []
        scan_results = {
            "session_id": session_id,
            "start_time": datetime.now(),
            "scan_duration": scan_duration,
            "wifi_results": {},
            "bluetooth_results": {},
            "crowd_estimation": {},
        }

        try:
            # Split scan time between WiFi and Bluetooth
            wifi_duration = scan_duration // 2
            bluetooth_duration = scan_duration - wifi_duration

            # Scan WiFi devices
            self.logger.info(f"📡 Phase 1: WiFi scanning ({wifi_duration}s)")
            wifi_devices = await self.scan_wifi_networks(wifi_duration)
            all_detected_devices.extend(wifi_devices)

            scan_results["wifi_results"] = {
                "devices_detected": len(wifi_devices),
                "scan_duration": wifi_duration,
                "device_categories": {},
            }

            # Categorize WiFi devices
            for device in wifi_devices:
                category = device.device_category
                if category not in scan_results["wifi_results"]["device_categories"]:
                    scan_results["wifi_results"]["device_categories"][category] = 0
                scan_results["wifi_results"]["device_categories"][category] += 1

            # Brief pause between scans
            await asyncio.sleep(2)

            # Scan Bluetooth devices
            self.logger.info(f"🔵 Phase 2: Bluetooth scanning ({bluetooth_duration}s)")
            bluetooth_devices = await self.scan_bluetooth_devices(bluetooth_duration)
            all_detected_devices.extend(bluetooth_devices)

            scan_results["bluetooth_results"] = {
                "devices_detected": len(bluetooth_devices),
                "scan_duration": bluetooth_duration,
                "device_categories": {},
            }

            # Categorize Bluetooth devices
            for device in bluetooth_devices:
                category = device.device_category
                if (
                    category
                    not in scan_results["bluetooth_results"]["device_categories"]
                ):
                    scan_results["bluetooth_results"]["device_categories"][category] = 0
                scan_results["bluetooth_results"]["device_categories"][category] += 1

            # Remove duplicates (devices detected by both WiFi and Bluetooth)
            unique_devices = self._deduplicate_devices(all_detected_devices)

            # Update device tracking database
            for device in unique_devices:
                self.update_device_tracking(device, session_id)

            # Estimate crowd size
            self.logger.info("📊 Phase 3: Crowd estimation")
            crowd_estimation = self.estimate_crowd_from_devices(unique_devices)
            scan_results["crowd_estimation"] = crowd_estimation

            # Record session summary
            self._record_scan_session(scan_results)

            # Final results summary
            scan_results["end_time"] = datetime.now()
            scan_results["total_unique_devices"] = len(unique_devices)
            scan_results["scan_success"] = True

            self.logger.info(
                f"✅ Scan complete: {len(unique_devices)} devices, "
                f"{crowd_estimation['estimated_people']} estimated people "
                f"(confidence: {crowd_estimation['confidence']:.1%})"
            )

        except Exception as e:
            self.logger.error(f"Comprehensive scan error: {e}")
            scan_results["scan_success"] = False
            scan_results["error"] = str(e)

        return scan_results

    def _deduplicate_devices(
        self, devices: List[WirelessDevice]
    ) -> List[WirelessDevice]:
        """
        Remove duplicate devices detected by multiple methods.

        Some devices might be detected by both WiFi and Bluetooth scanning.
        This method identifies and merges such duplicates.
        """

        device_map = {}

        for device in devices:
            mac = device.mac_address

            if mac in device_map:
                existing = device_map[mac]

                # Merge device information
                # Keep the detection with higher confidence or better information
                if (
                    device.confidence_score > existing.confidence_score
                    or device.device_name != "Unknown Device"
                    and existing.device_name in ["Unknown Device", "Hidden Network"]
                ):

                    # Update with better information but preserve detection methods
                    existing.device_name = (
                        device.device_name
                        if device.device_name != "Unknown Device"
                        else existing.device_name
                    )
                    existing.signal_strength = max(
                        device.signal_strength, existing.signal_strength
                    )
                    existing.device_type = (
                        f"{existing.device_type}+{device.device_type}"
                    )
                    existing.confidence_score = max(
                        device.confidence_score, existing.confidence_score
                    )
                    existing.detection_count += device.detection_count

                    # Take the closer distance estimate
                    existing.estimated_distance = min(
                        device.estimated_distance, existing.estimated_distance
                    )
            else:
                device_map[mac] = device

        return list(device_map.values())

    def _record_scan_session(self, scan_results: Dict):
        """Record scan session summary in database"""

        try:
            cursor = self.db_connection.cursor()

            crowd_est = scan_results.get("crowd_estimation", {})

            cursor.execute(
                """
                INSERT INTO scan_sessions 
                (session_id, start_time, end_time, total_devices, mobile_devices,
                 estimated_people, confidence_score, scan_method, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    scan_results["session_id"],
                    scan_results["start_time"].isoformat(),
                    scan_results.get("end_time", datetime.now()).isoformat(),
                    scan_results.get("total_unique_devices", 0),
                    crowd_est.get("device_breakdown", {}).get("mobile_phones", 0),
                    crowd_est.get("estimated_people", 0),
                    crowd_est.get("confidence", 0.0),
                    "comprehensive_wireless_scan",
                    json.dumps(
                        {
                            "wifi_devices": scan_results.get("wifi_results", {}),
                            "bluetooth_devices": scan_results.get(
                                "bluetooth_results", {}
                            ),
                            "system_capabilities": self.system_capabilities,
                        }
                    ),
                ),
            )

            self.db_connection.commit()

        except Exception as e:
            self.logger.error(f"Failed to record scan session: {e}")
