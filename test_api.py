import requests
import json

BASE_URL = "http://localhost:8000"

# ---------- Basic tests ----------

def test_health():
    r = requests.get(f"{BASE_URL}/health")
    print("Health check:", r.json())

def test_predict_risk():
    payload = {
        "request_id": "test-123",
        "tourist_id": "T-001",
        "device": {"platform": "android", "battery_pct": 75},
        "timestamps": {"sent_at": "2025-09-22T12:00:00Z"},
        "gps_fixes": [
            {"t": "2025-09-22T11:58:00Z", "lat": 26.9121, "lon": 75.7873, "speed_mps": 1.2, "bearing_deg": 95},
            {"t": "2025-09-22T11:59:00Z", "lat": 26.9124, "lon": 75.7882, "speed_mps": 1.3, "bearing_deg": 96}
        ],
        "context": {"network": "online", "terrain": "mountain", "mode": "trek"}
    }
    r = requests.post(f"{BASE_URL}/predict_risk", json=payload)
    print("Status Code:", r.status_code)
    print("Response:", json.dumps(r.json(), indent=2))

# ---------- Step 2: geofence + route deviation ----------

def test_geofence_violation():
    payload = {
        "request_id": "test-geofence",
        "tourist_id": "T-003",
        "device": {"platform": "android"},
        "timestamps": {"sent_at": "2025-09-22T12:00:00Z"},
        "gps_fixes": [
            {"t": "2025-09-22T11:58:00Z", "lat": 26.9000, "lon": 75.7700, "speed_mps": 1.2},
            # Inside sample restricted polygon (26.9100-26.9120, 75.7800-75.7820)
            {"t": "2025-09-22T11:59:00Z", "lat": 26.9110, "lon": 75.7810, "speed_mps": 1.0}
        ],
        "context": {"terrain": "mountain", "mode": "trek"}
    }
    r = requests.post(f"{BASE_URL}/predict_risk", json=payload)
    print("Geofence Test Response:", json.dumps(r.json(), indent=2))

def test_route_deviation():
    """Enhanced route deviation test showing OFF_ROUTE with distance and duration"""
    payload = {
        "request_id": "test-deviation",
        "tourist_id": "T-004",
        "device": {"platform": "android"},
        "timestamps": {"sent_at": "2025-09-22T12:00:00Z"},
        "gps_fixes": [
            # Start near planned route
            {"t": "2025-09-22T11:50:00Z", "lat": 26.9110, "lon": 75.7870, "speed_mps": 1.5},
            {"t": "2025-09-22T11:51:00Z", "lat": 26.9115, "lon": 75.7875, "speed_mps": 1.8},
            # Gradually move off-route (significant deviation)
            {"t": "2025-09-22T11:52:00Z", "lat": 26.9140, "lon": 75.7920, "speed_mps": 2.2},
            {"t": "2025-09-22T11:53:00Z", "lat": 26.9180, "lon": 75.7980, "speed_mps": 2.5},
            # Very far off-route - should trigger critical distance
            {"t": "2025-09-22T11:54:00Z", "lat": 26.9250, "lon": 75.8100, "speed_mps": 1.2},
            {"t": "2025-09-22T11:55:00Z", "lat": 26.9280, "lon": 75.8150, "speed_mps": 1.0},
            # Continue off-route for duration trigger  
            {"t": "2025-09-22T11:58:00Z", "lat": 26.9300, "lon": 75.8200, "speed_mps": 1.5},
            {"t": "2025-09-22T12:02:00Z", "lat": 26.9320, "lon": 75.8250, "speed_mps": 1.8}
        ],
        "itinerary": {
            "waypoints": [
                {"lat": 26.9110, "lon": 75.7870},  # Start point
                {"lat": 26.9115, "lon": 75.7880},  # Planned route
                {"lat": 26.9120, "lon": 75.7890},  # continues straight
                {"lat": 26.9125, "lon": 75.7900},  # instead of north-east deviation
                {"lat": 26.9130, "lon": 75.7910}   # End point
            ]
        },
        "context": {"terrain": "mountain", "mode": "trek"}
    }
    r = requests.post(f"{BASE_URL}/predict_risk", json=payload)
    print("Enhanced Route Deviation Test Response:", json.dumps(r.json(), indent=2))


def test_combined_risks():
    payload = {
        "request_id": "test-combined",
        "tourist_id": "T-005",
        "device": {"platform": "android"},
        "timestamps": {"sent_at": "2025-09-22T12:00:00Z"},
        "gps_fixes": [
            # In restricted zone + long stop
            {"t": "2025-09-22T11:50:00Z", "lat": 26.9105, "lon": 75.7805, "speed_mps": 15.0},
            {"t": "2025-09-22T11:51:00Z", "lat": 26.9110, "lon": 75.7810, "speed_mps": 0.0},
            {"t": "2025-09-22T12:10:00Z", "lat": 26.9110, "lon": 75.7810, "speed_mps": 0.0}
        ],
        "context": {"terrain": "mountain", "mode": "trek"}
    }
    r = requests.post(f"{BASE_URL}/predict_risk", json=payload)
    print("Combined Risks Test Response:", json.dumps(r.json(), indent=2))

# ---------- Step 3: ML + admin ----------

def test_ml_anomaly_detection():
    payload = {
        "request_id": "test-ml-anomaly",
        "tourist_id": "T-006",
        "device": {"platform": "android"},
        "timestamps": {"sent_at": "2025-09-22T12:00:00Z"},
        "gps_fixes": [
            {"t": "2025-09-22T11:45:00Z", "lat": 26.9000, "lon": 75.7700, "speed_mps": 20.0, "bearing_deg": 0},
            {"t": "2025-09-22T11:46:00Z", "lat": 26.9100, "lon": 75.7800, "speed_mps": 25.0, "bearing_deg": 90},
            {"t": "2025-09-22T11:47:00Z", "lat": 26.9050, "lon": 75.7750, "speed_mps": 0.0, "bearing_deg": 180},
            {"t": "2025-09-22T12:20:00Z", "lat": 26.9050, "lon": 75.7750, "speed_mps": 0.0, "bearing_deg": 180}
        ],
        "context": {"terrain": "mountain", "mode": "trek"}
    }
    r = requests.post(f"{BASE_URL}/predict_risk", json=payload)
    print("ML Anomaly Test Response:", json.dumps(r.json(), indent=2))

def test_admin_endpoints():
    print("Testing admin endpoints...")
    r = requests.get(f"{BASE_URL}/admin/status")
    print("System Status:", json.dumps(r.json(), indent=2))
    hazard_payload = {
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "id": "flood-001",
                    "name": "Flash Flood Zone",
                    "severity": "high",
                    "ttl_utc": "2025-09-22T18:00:00Z"
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[
                        [75.7900, 26.9200],
                        [75.7950, 26.9200],
                        [75.7950, 26.9250],
                        [75.7900, 26.9250],
                        [75.7900, 26.9200]
                    ]]
                }
            }
        ]
    }
    r = requests.post(f"{BASE_URL}/admin/hazards", json=hazard_payload)
    print("Hazard Update Response:", json.dumps(r.json(), indent=2))

def test_terrain_mode_variations():
    """Test different terrain and mode combinations"""
    
    # Urban driving - higher speed tolerance
    urban_drive_payload = {
        "request_id": "test-urban-drive",
        "tourist_id": "T-007",
        "device": {"platform": "android"},
        "timestamps": {"sent_at": "2025-09-22T12:00:00Z"},
        "gps_fixes": [
            {"t": "2025-09-22T11:58:00Z", "lat": 26.9000, "lon": 75.7700, "speed_mps": 18.0},  # 64.8 km/h
            {"t": "2025-09-22T11:59:00Z", "lat": 26.9020, "lon": 75.7720, "speed_mps": 22.0}   # 79.2 km/h
        ],
        "context": {"terrain": "urban", "mode": "drive"}
    }
    r = requests.post(f"{BASE_URL}/predict_risk", json=urban_drive_payload)
    print("Urban Driving Test:", json.dumps(r.json()["risk"], indent=2))
    
    # Forest trek with long stop (higher tolerance)
    forest_trek_payload = {
        "request_id": "test-forest-trek",
        "tourist_id": "T-008", 
        "device": {"platform": "android"},
        "timestamps": {"sent_at": "2025-09-22T12:00:00Z"},
        "gps_fixes": [
            {"t": "2025-09-22T11:30:00Z", "lat": 26.9100, "lon": 75.7800, "speed_mps": 1.5},
            {"t": "2025-09-22T11:31:00Z", "lat": 26.9105, "lon": 75.7805, "speed_mps": 0.0},
            {"t": "2025-09-22T12:10:00Z", "lat": 26.9105, "lon": 75.7805, "speed_mps": 0.0}  # 39 min stop
        ],
        "context": {"terrain": "forest", "mode": "trek"}
    }
    r = requests.post(f"{BASE_URL}/predict_risk", json=forest_trek_payload)
    print("Forest Trek Long Stop Test:", json.dumps(r.json()["risk"], indent=2))

def test_comprehensive_off_route_scenario():
    """Test comprehensive off-route scenario with multiple triggers"""
    payload = {
        "request_id": "test-comprehensive-offroute",
        "tourist_id": "T-009",
        "device": {"platform": "android"},
        "timestamps": {"sent_at": "2025-09-22T12:00:00Z"},
        "gps_fixes": [
            # Start on route
            {"t": "2025-09-22T11:40:00Z", "lat": 26.9110, "lon": 75.7870, "speed_mps": 1.8},
            # Immediately go very far off route in mountain terrain
            {"t": "2025-09-22T11:42:00Z", "lat": 26.9200, "lon": 75.8000, "speed_mps": 2.5},  # ~600m deviation
            {"t": "2025-09-22T11:45:00Z", "lat": 26.9250, "lon": 75.8100, "speed_mps": 1.5},  # Still far
            {"t": "2025-09-22T11:50:00Z", "lat": 26.9280, "lon": 75.8150, "speed_mps": 1.2},  # Continue far
            {"t": "2025-09-22T11:55:00Z", "lat": 26.9300, "lon": 75.8200, "speed_mps": 1.0},  # 15+ min off-route
            {"t": "2025-09-22T12:00:00Z", "lat": 26.9320, "lon": 75.8250, "speed_mps": 1.8}   # Still off-route
        ],
        "itinerary": {
            "waypoints": [
                {"lat": 26.9110, "lon": 75.7870},
                {"lat": 26.9115, "lon": 75.7880},
                {"lat": 26.9120, "lon": 75.7890}
            ]
        },
        "context": {"terrain": "mountain", "mode": "trek"}
    }
    r = requests.post(f"{BASE_URL}/predict_risk", json=payload)
    print("Comprehensive Off-Route Test Response:", json.dumps(r.json(), indent=2))

def test_extreme_route_deviation():
    """Test with coordinates that will definitely trigger OFF_ROUTE"""
    payload = {
        "request_id": "test-extreme-deviation",
        "tourist_id": "T-010",
        "device": {"platform": "android"},
        "timestamps": {"sent_at": "2025-09-22T12:00:00Z"},
        "gps_fixes": [
            # Start on planned route
            {"t": "2025-09-22T11:50:00Z", "lat": 26.9110, "lon": 75.7870, "speed_mps": 1.5},
            # Go VERY far off route (several kilometers away) 
            {"t": "2025-09-22T11:52:00Z", "lat": 26.9500, "lon": 75.8500, "speed_mps": 2.0},  # ~5km+ deviation
            {"t": "2025-09-22T11:55:00Z", "lat": 26.9600, "lon": 75.8600, "speed_mps": 1.8},  # Even further
            {"t": "2025-09-22T12:00:00Z", "lat": 26.9700, "lon": 75.8700, "speed_mps": 1.5},  # 10+ min off-route
            {"t": "2025-09-22T12:05:00Z", "lat": 26.9800, "lon": 75.8800, "speed_mps": 1.2},  # 15+ min off-route
        ],
        "itinerary": {
            "waypoints": [
                {"lat": 26.9110, "lon": 75.7870},  # Start
                {"lat": 26.9115, "lon": 75.7880},  # Short route
                {"lat": 26.9120, "lon": 75.7890}   # End
            ]
        },
        "context": {"terrain": "mountain", "mode": "trek"}
    }
    r = requests.post(f"{BASE_URL}/predict_risk", json=payload)
    print("Extreme Route Deviation Test Response:", json.dumps(r.json()["risk"], indent=2))

def test_urban_walk_small_deviation():
    """Test small deviation in urban environment (should be flagged due to low threshold)"""
    payload = {
        "request_id": "test-urban-deviation",
        "tourist_id": "T-011", 
        "device": {"platform": "android"},
        "timestamps": {"sent_at": "2025-09-22T12:00:00Z"},
        "gps_fixes": [
            {"t": "2025-09-22T11:55:00Z", "lat": 26.9110, "lon": 75.7870, "speed_mps": 1.2},
            # 200m deviation in urban (should exceed 150m critical threshold)  
            {"t": "2025-09-22T11:57:00Z", "lat": 26.9130, "lon": 75.7890, "speed_mps": 1.4},
            {"t": "2025-09-22T12:00:00Z", "lat": 26.9140, "lon": 75.7900, "speed_mps": 1.1},  # 5+ min off-route
        ],
        "itinerary": {
            "waypoints": [
                {"lat": 26.9110, "lon": 75.7870},
                {"lat": 26.9111, "lon": 75.7871}, # Very close route  
                {"lat": 26.9112, "lon": 75.7872}
            ]
        },
        "context": {"terrain": "urban", "mode": "walk"}  # Urban = 50m warning, 150m critical
    }
    r = requests.post(f"{BASE_URL}/predict_risk", json=payload)
    print("Urban Walk Small Deviation Test Response:", json.dumps(r.json()["risk"], indent=2))


if __name__ == "__main__":
    print("Testing Enhanced GPS Risk Engine with Context-Aware Thresholds...")
    test_health()
    print("\n" + "="*70 + "\n")
    test_predict_risk()
    print("\n" + "="*70 + "\n")
    test_geofence_violation()
    print("\n" + "="*70 + "\n")
    test_route_deviation()
    print("\n" + "="*70 + "\n")
    test_combined_risks()
    print("\n" + "="*70 + "\n")
    test_ml_anomaly_detection()
    print("\n" + "="*70 + "\n")
    test_terrain_mode_variations()
    print("\n" + "="*70 + "\n")
    test_comprehensive_off_route_scenario()
    print("\n" + "="*70 + "\n")
    test_extreme_route_deviation()
    print("\n" + "="*70 + "\n")
    test_urban_walk_small_deviation()
    print("\n" + "="*70 + "\n")
    test_admin_endpoints()