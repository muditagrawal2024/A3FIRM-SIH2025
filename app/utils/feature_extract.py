from typing import List, Optional, Dict, Any, Union
from datetime import datetime, timezone
import math

ISO = "%Y-%m-%dT%H:%M:%S%z"

def _to_dt(val: Union[str, datetime]) -> datetime:
    """Normalize any timestamp to timezone-aware UTC datetime."""
    if isinstance(val, datetime):
        # Ensure tz-aware in UTC
        if val.tzinfo is None:
            return val.replace(tzinfo=timezone.utc)
        return val.astimezone(timezone.utc)
    if isinstance(val, str):
        # Accept ...Z and ...+00:00 formats
        if val.endswith("Z"):
            val = val.replace("Z", "+00:00")
        # If string lacks seconds, datetime.fromisoformat still works if well-formed
        try:
            dt = datetime.fromisoformat(val)
        except ValueError:
            # Fallback: try trimming subseconds
            if "." in val:
                base = val.split(".")[0]
                suffix = "+00:00" if "+" not in val and "Z" not in val else ""
                dt = datetime.fromisoformat(base + suffix)
            else:
                # last resort, assume UTC with no tz
                dt = datetime.fromisoformat(val)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    # Unknown type; default to now to avoid crash
    return datetime.now(timezone.utc)

def extract_gps_features(gps_fixes: List[Dict], context: Optional[Dict] = None) -> Dict[str, Any]:
    """Extract features from GPS trace for anomaly detection. Returns fully numeric fields."""
    points = []
    for fix in gps_fixes:
        # Normalize access (pydantic dict or raw dict)
        t = fix.get("t") if isinstance(fix, dict) else getattr(fix, "t", None)
        lat = fix.get("lat") if isinstance(fix, dict) else getattr(fix, "lat", None)
        lon = fix.get("lon") if isinstance(fix, dict) else getattr(fix, "lon", None)
        speed = fix.get("speed_mps") if isinstance(fix, dict) else getattr(fix, "speed_mps", None)
        bearing = fix.get("bearing_deg") if isinstance(fix, dict) else getattr(fix, "bearing_deg", None)
        if t is None or lat is None or lon is None:
            continue
        points.append({
            "t": _to_dt(t),
            "lat": float(lat),
            "lon": float(lon),
            "speed_mps": float(speed) if speed is not None else None,
            "bearing_deg": float(bearing) if bearing is not None else None
        })

    num_points = len(points)
    if num_points < 2:
        return {
            "num_points": 0.0,
            "duration_minutes": 0.0,
            "avg_speed": 0.0,
            "max_speed": 0.0,
            "speed_variance": 0.0,
            "stop_duration": 0.0,
            "heading_changes": 0.0,
            "total_distance": 0.0,
            "max_dist_to_route": 0.0,
            "avg_dist_to_route": 0.0,
            "off_route_duration": 0.0,
            "off_route_percentage": 0.0
        }

    # Ensure monotonic timestamps by sorting
    points.sort(key=lambda p: p["t"])

    start_time = points[0]["t"]
    end_time = points[-1]["t"]
    duration_secs = max(0.0, (end_time - start_time).total_seconds())
    duration_minutes = duration_secs / 60.0

    speeds = []
    distances = []
    heading_changes = []

    for i in range(1, num_points):
        prev = points[i-1]
        curr = points[i]
        # Distance
        dist = haversine_distance(prev["lat"], prev["lon"], curr["lat"], curr["lon"])
        distances.append(dist)
        # Time delta
        dt = max(0.0, (curr["t"] - prev["t"]).total_seconds())
        # Speed calc from distance if no speed provided
        if dt > 0:
            sp = dist / dt
            # Prefer sensor speed if provided, else computed
            use_speed = curr["speed_mps"] if curr["speed_mps"] is not None else sp
            speeds.append(float(use_speed))
        # Heading changes
        b1 = prev["bearing_deg"]
        b2 = curr["bearing_deg"]
        if b1 is not None and b2 is not None:
            d = abs(b2 - b1)
            if d > 180.0:
                d = 360.0 - d
            heading_changes.append(d)

    avg_speed = float(sum(speeds) / len(speeds)) if speeds else 0.0
    max_speed = float(max(speeds)) if speeds else 0.0
    speed_variance = float(sum((s - avg_speed) ** 2 for s in speeds) / len(speeds)) if speeds else 0.0
    total_distance = float(sum(distances))

    # Stop duration estimate: proportion of time with speed < 0.5 m/s
    stop_fraction = float(sum(1 for s in speeds if s < 0.5) / len(speeds)) if speeds else 0.0
    stop_duration = float(stop_fraction * duration_minutes)

    # Base features
    base_features = {
        "num_points": float(num_points),
        "duration_minutes": float(duration_minutes),
        "avg_speed": float(avg_speed),
        "max_speed": float(max_speed),
        "speed_variance": float(speed_variance),
        "stop_duration": float(stop_duration),
        "heading_changes": float(sum(heading_changes)) if heading_changes else 0.0,
        "total_distance": float(total_distance)
    }

    # Add route deviation features if context has itinerary
    if context and 'itinerary' in context:
        route_features = calculate_route_deviation_features(points, context['itinerary'])
        base_features.update(route_features)
    else:
        # Add zero route deviation features when no itinerary
        base_features.update({
            "max_dist_to_route": 0.0,
            "avg_dist_to_route": 0.0,
            "off_route_duration": 0.0,
            "off_route_percentage": 0.0
        })

    return base_features


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371000.0
    lat1_rad = math.radians(lat1)
    lat2_rad = math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat/2.0) ** 2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon/2.0) ** 2
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(1e-12, 1.0 - a)))
    return float(R * c)
def calculate_route_deviation_features(gps_fixes: List[Dict], itinerary: Optional[Dict] = None) -> Dict[str, float]:
    """Calculate route deviation metrics if itinerary is provided"""
    
    if not itinerary:
        return {
            "max_dist_to_route": 0.0,
            "avg_dist_to_route": 0.0,
            "off_route_duration": 0.0,
            "off_route_percentage": 0.0
        }
    
    # Parse itinerary polyline (simplified - assumes waypoints for now)
    route_points = []
    if "waypoints" in itinerary:
        route_points = [(wp['lat'], wp['lon']) for wp in itinerary['waypoints']]
    elif "polyline" in itinerary and isinstance(itinerary["polyline"], list):
        # Assume it's already decoded coordinates
        route_points = [(p[0], p[1]) for p in itinerary["polyline"]]
    
    if len(route_points) < 2:
        return {
            "max_dist_to_route": 0.0,
            "avg_dist_to_route": 0.0,
            "off_route_duration": 0.0,
            "off_route_percentage": 0.0
        }
    
    # Calculate distance from each GPS fix to nearest route segment
    distances_to_route = []
    off_route_threshold = 100.0  # meters
    
    for fix in gps_fixes:
        # Handle both dict and normalized point formats
        if isinstance(fix, dict) and 't' in fix:
            lat = fix.get('lat') if 'lat' in fix else fix.get('lat')
            lon = fix.get('lon') if 'lon' in fix else fix.get('lon')
        else:
            lat = fix.get('lat') if isinstance(fix, dict) else getattr(fix, 'lat', None)
            lon = fix.get('lon') if isinstance(fix, dict) else getattr(fix, 'lon', None)
        
        if lat is None or lon is None:
            continue
            
        min_dist = float('inf')
        
        # Find minimum distance to any route segment
        for i in range(len(route_points) - 1):
            start_lat, start_lon = route_points[i]
            end_lat, end_lon = route_points[i + 1]
            
            dist = distance_point_to_segment(
                lat, lon, start_lat, start_lon, end_lat, end_lon
            )
            min_dist = min(min_dist, dist)
        
        distances_to_route.append(min_dist)
    
    # Calculate metrics
    max_dist = max(distances_to_route) if distances_to_route else 0.0
    avg_dist = sum(distances_to_route) / len(distances_to_route) if distances_to_route else 0.0
    
    # Calculate off-route duration (simplified)
    off_route_points = sum(1 for d in distances_to_route if d > off_route_threshold)
    off_route_percentage = (off_route_points / len(distances_to_route)) if distances_to_route else 0.0
    
    # Estimate duration (assumes roughly equal time between points)
    if len(gps_fixes) >= 2:
        # Use first and last timestamps
        first_fix = gps_fixes[0]
        last_fix = gps_fixes[-1]
        
        start_time = _to_dt(first_fix.get('t') if isinstance(first_fix, dict) else first_fix.t)
        end_time = _to_dt(last_fix.get('t') if isinstance(last_fix, dict) else last_fix.t)
        total_duration = (end_time - start_time).total_seconds() / 60.0  # minutes
        off_route_duration = total_duration * off_route_percentage
    else:
        off_route_duration = 0.0
    
    return {
        "max_dist_to_route": float(max_dist),
        "avg_dist_to_route": float(avg_dist),
        "off_route_duration": float(off_route_duration),
        "off_route_percentage": float(off_route_percentage)
    }


def distance_point_to_segment(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    """Distance from point to line segment in meters (same as in geo_utils)"""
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
        return math.sqrt((px_m - x1_m)**2 + (py_m - y1_m)**2)
    
    t = max(0, min(1, ((px_m - x1_m) * dx + (py_m - y1_m) * dy) / (dx*dx + dy*dy)))
    
    closest_x = x1_m + t * dx
    closest_y = y1_m + t * dy
    
    return math.sqrt((px_m - closest_x)**2 + (py_m - closest_y)**2)
