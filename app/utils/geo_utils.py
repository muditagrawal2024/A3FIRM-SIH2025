from typing import List, Dict, Any, Optional, Tuple
import json
import os
from datetime import datetime, timezone
import math

try:
    from shapely.geometry import Point, Polygon, LineString
    from shapely.ops import transform
    SHAPELY_AVAILABLE = True
except ImportError:
    SHAPELY_AVAILABLE = False
    print("Warning: shapely not installed. Install with 'pip install shapely' for better geofencing")

class GeofenceEngine:
    def __init__(self, data_dir: str = "app/data"):
        self.data_dir = data_dir
        self.restricted_zones = []
        self.caution_zones = []
        self.safe_corridors = []
        self.hazard_overlays = []
        self.load_static_geofences()
    
    def load_static_geofences(self):
        """Load static geofences from JSON files"""
        try:
            # Load restricted zones
            restricted_path = os.path.join(self.data_dir, "geofences", "restricted_zones.geojson")
            if os.path.exists(restricted_path):
                with open(restricted_path, 'r') as f:
                    data = json.load(f)
                    self.restricted_zones = data.get('features', [])
            
            # Load safe corridors
            corridors_path = os.path.join(self.data_dir, "geofences", "safe_corridors.geojson")
            if os.path.exists(corridors_path):
                with open(corridors_path, 'r') as f:
                    data = json.load(f)
                    self.safe_corridors = data.get('features', [])
                    
        except Exception as e:
            print(f"Warning: Could not load geofences: {e}")
    
    def update_hazard_overlays(self, hazard_features: List[Dict]):
        """Update dynamic hazard overlays with TTL"""
        current_time = datetime.now(timezone.utc)
        
        # Filter out expired hazards
        active_hazards = []
        for hazard in hazard_features:
            props = hazard.get('properties', {})
            ttl_str = props.get('ttl_utc')
            if ttl_str:
                try:
                    ttl_time = datetime.fromisoformat(ttl_str.replace('Z', '+00:00'))
                    if current_time < ttl_time:
                        active_hazards.append(hazard)
                except:
                    # If TTL parsing fails, include the hazard
                    active_hazards.append(hazard)
            else:
                active_hazards.append(hazard)
        
        self.hazard_overlays = active_hazards

def check_geofences(gps_fixes: List[Dict], geofence_engine: Optional[GeofenceEngine] = None) -> List[Dict]:
    """Check GPS fixes against geofences and return deduplicated alerts"""
    if not geofence_engine:
        geofence_engine = GeofenceEngine()
    
    alerts = []
    triggered_zones = set()  # Track already triggered zones
    
    for i, fix in enumerate(gps_fixes):
        lat = fix.get('lat') if isinstance(fix, dict) else fix.lat
        lon = fix.get('lon') if isinstance(fix, dict) else fix.lon
        timestamp = fix.get('t') if isinstance(fix, dict) else fix.t
        
        # Check restricted zones
        for zone in geofence_engine.restricted_zones:
            zone_id = zone['properties'].get('id', f'zone-{i}')
            if point_in_geojson_feature(lat, lon, zone) and zone_id not in triggered_zones:
                triggered_zones.add(zone_id)
                alerts.append({
                    "type": "restricted",
                    "id": zone_id,
                    "name": zone['properties'].get('name', 'Restricted Area'),
                    "severity": zone['properties'].get('severity', 'high'),
                    "entered": True,
                    "at_utc": timestamp,
                    "coordinates": [lon, lat]
                })
        
        # Check hazard overlays
        for hazard in geofence_engine.hazard_overlays:
            hazard_id = hazard['properties'].get('id', f'hazard-{i}')
            if point_in_geojson_feature(lat, lon, hazard) and hazard_id not in triggered_zones:
                triggered_zones.add(hazard_id)
                alerts.append({
                    "type": "hazard",
                    "id": hazard_id,
                    "name": hazard['properties'].get('name', 'Hazardous Area'),
                    "severity": hazard['properties'].get('severity', 'medium'),
                    "entered": True,
                    "at_utc": timestamp,
                    "coordinates": [lon, lat]
                })
    
    return alerts


def point_in_geojson_feature(lat: float, lon: float, feature: Dict) -> bool:
    """Check if point is inside a GeoJSON feature"""
    geometry = feature.get('geometry', {})
    geom_type = geometry.get('type')
    coordinates = geometry.get('coordinates', [])
    
    if geom_type == 'Polygon':
        if SHAPELY_AVAILABLE:
            polygon = Polygon(coordinates[0])  # Exterior ring only for simplicity
            point = Point(lon, lat)
            return polygon.contains(point)
        else:
            # Fallback to ray casting
            return point_in_polygon(lat, lon, coordinates[0])
    
    elif geom_type == 'LineString':
        # For corridors, check if point is within buffer distance
        buffer_meters = feature.get('properties', {}).get('width_meters', 50)
        return point_near_linestring(lat, lon, coordinates, buffer_meters)
    
    return False

def point_in_polygon(lat: float, lon: float, polygon_coords: List[List[float]]) -> bool:
    """Ray casting algorithm for point in polygon"""
    x, y = lon, lat
    n = len(polygon_coords)
    inside = False
    
    p1x, p1y = polygon_coords[0]
    for i in range(1, n + 1):
        p2x, p2y = polygon_coords[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y
    
    return inside

def point_near_linestring(lat: float, lon: float, line_coords: List[List[float]], buffer_meters: float) -> bool:
    """Check if point is within buffer distance of a line"""
    point_lat, point_lon = lat, lon
    min_distance = float('inf')
    
    for i in range(len(line_coords) - 1):
        seg_start = line_coords[i]
        seg_end = line_coords[i + 1]
        
        # Calculate distance from point to line segment
        dist = distance_point_to_segment(
            point_lat, point_lon,
            seg_start[1], seg_start[0],  # lat, lon
            seg_end[1], seg_end[0]       # lat, lon
        )
        min_distance = min(min_distance, dist)
    
    return min_distance <= buffer_meters

def distance_point_to_segment(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    """Distance from point to line segment in meters"""
    # Convert to approximate Cartesian coordinates (good enough for small distances)
    # This is a simplified version - for production use proper projection
    
    # Convert degrees to approximate meters
    lat_to_m = 111000  # 1 degree latitude ≈ 111km
    lon_to_m = lat_to_m * math.cos(math.radians(py))
    
    # Convert to Cartesian
    px_m = px * lon_to_m
    py_m = py * lat_to_m
    x1_m = x1 * lon_to_m 
    y1_m = y1 * lat_to_m
    x2_m = x2 * lon_to_m
    y2_m = y2 * lat_to_m
    
    # Vector from start to end of segment
    dx = x2_m - x1_m
    dy = y2_m - y1_m
    
    if dx == 0 and dy == 0:
        # Segment is a point
        return math.sqrt((px_m - x1_m)**2 + (py_m - y1_m)**2)
    
    # Parameter t represents position along segment
    t = max(0, min(1, ((px_m - x1_m) * dx + (py_m - y1_m) * dy) / (dx*dx + dy*dy)))
    
    # Closest point on segment
    closest_x = x1_m + t * dx
    closest_y = y1_m + t * dy
    
    # Distance from point to closest point on segment
    return math.sqrt((px_m - closest_x)**2 + (py_m - closest_y)**2)

def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate distance between two GPS points in meters"""
    R = 6371000  # Earth's radius in meters
    
    lat1_rad = math.radians(lat1)
    lat2_rad = math.radians(lat2)
    delta_lat = math.radians(lat2 - lat1)
    delta_lon = math.radians(lon2 - lon1)
    
    a = (math.sin(delta_lat/2) * math.sin(delta_lat/2) + 
         math.cos(lat1_rad) * math.cos(lat2_rad) * 
         math.sin(delta_lon/2) * math.sin(delta_lon/2))
    
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
    return R * c
