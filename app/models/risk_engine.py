from app.models.schemas import RiskRequest
from app.utils.feature_extract import extract_gps_features
from app.utils.geo_utils import check_geofences, GeofenceEngine
from app.ml.anomaly_detector import GPSAnomalyDetector
from datetime import datetime
import logging

class GPSRiskEngine:
    def __init__(self):
        self.model_version = "gpsrisk-2.1.0"
        self.geofence_version = "geo-2025-09-22"
        self.geofence_engine = GeofenceEngine()
        self.ml_detector = GPSAnomalyDetector()
        if not self.ml_detector.is_trained:
            logging.info("Training ML model...")
            self.ml_detector.train()
        
        # Context-aware thresholds
        self.thresholds = {
            # Speed thresholds by mode (m/s)
            "speed": {
                "walk": {"max": 2.5, "typical": 1.4},
                "trek": {"max": 3.0, "typical": 1.8},
                "drive": {"max": 25.0, "typical": 15.0},
                "unknown": {"max": 3.0, "typical": 2.0}
            },
            # Stop duration by terrain (minutes)
            "stop_duration": {
                "urban": {"prolonged": 10, "critical": 30},
                "rural": {"prolonged": 15, "critical": 45},
                "mountain": {"prolonged": 20, "critical": 60},
                "forest": {"prolonged": 25, "critical": 90},
                "coastal": {"prolonged": 12, "critical": 35},
                "unknown": {"prolonged": 15, "critical": 45}
            },
            # Route deviation by terrain (meters)
            "route_deviation": {
                "urban": {"warning": 50, "critical": 150},
                "rural": {"warning": 100, "critical": 300},
                "mountain": {"warning": 150, "critical": 500},
                "forest": {"warning": 75, "critical": 200},
                "coastal": {"warning": 80, "critical": 250},
                "unknown": {"warning": 100, "critical": 300}
            },
            # Off-route duration by mode (minutes)
            "off_route_duration": {
                "walk": {"warning": 5, "critical": 15},
                "trek": {"warning": 10, "critical": 30},
                "drive": {"warning": 3, "critical": 10},
                "unknown": {"warning": 8, "critical": 20}
            },
            "ml_anomaly_threshold": 0.6
        }

    def evaluate_risk(self, request: RiskRequest) -> dict:
        # Convert inputs
        gps_fixes_dict = [fix.dict() for fix in request.gps_fixes]
        context_dict = request.context.dict() if request.context else {}
        if hasattr(request, 'itinerary') and request.itinerary:
            context_dict['itinerary'] = request.itinerary

        # Features + geofences
        features = extract_gps_features(gps_fixes_dict, context_dict)
        geofence_alerts = check_geofences(gps_fixes_dict, self.geofence_engine)

        # ML + rule anomalies
        anomaly_score, anomaly_reasons = self._detect_anomalies(features, context_dict)

        # Geofence risk
        geofence_score, geofence_reasons = self._calculate_geofence_risk(geofence_alerts)

        # Combine
        final_score = max(anomaly_score, geofence_score)
        all_reasons = anomaly_reasons + geofence_reasons

        return {
            "request_id": request.request_id,
            "tourist_id": request.tourist_id,
            "evaluated_at": datetime.utcnow(),
            "risk": {
                "score": final_score,
                "level": self._score_to_level(final_score),
                "reasons": all_reasons,
                "recommendation": self._get_recommendation(final_score, all_reasons),
                "next_check_secs": self._calculate_next_check_interval(final_score)
            },
            "geofence_triggers": geofence_alerts,
            "telemetry": {
                "model_version": self.model_version,
                "geofence_version": self.geofence_version,
                "features_used": list(features.keys()),
                "thresholds": self.thresholds
            }
        }

    def _detect_anomalies(self, features: dict, context: dict = None) -> tuple:
        """Enhanced anomaly detection with context-aware thresholds"""
        score = 0.0
        reasons = []
        
        # Get context
        mode = context.get('mode', 'unknown') if context else 'unknown'
        terrain = context.get('terrain', 'unknown') if context else 'unknown'
        
        # ML-based detection
        ml_score = self.ml_detector.predict_anomaly_score(features)
        if ml_score > self.thresholds["ml_anomaly_threshold"]:
            weight = min(0.7, ml_score)
            score += weight
            reasons.append({
                "code": "ML_ANOMALY_DETECTED",
                "detail": f"Machine learning model detected anomaly (confidence: {ml_score:.2f})",
                "weight": weight
            })

        # Context-aware speed anomaly detection
        max_speed = features.get("max_speed", 0.0)
        speed_thresholds = self.thresholds["speed"].get(mode, self.thresholds["speed"]["unknown"])
        
        if max_speed > speed_thresholds["max"]:
            # Scale weight based on how much over threshold
            excess_ratio = max_speed / speed_thresholds["max"]
            weight = min(0.5, 0.2 * excess_ratio)
            score += weight
            reasons.append({
                "code": "SPEED_ANOMALY",
                "detail": f"Max speed {max_speed:.1f} m/s exceeds {mode} threshold ({speed_thresholds['max']} m/s) in {terrain} terrain",
                "weight": weight
            })
        elif max_speed > speed_thresholds["typical"] * 1.8:  # 80% over typical
            weight = 0.2
            score += weight
            reasons.append({
                "code": "SPEED_ANOMALY",
                "detail": f"Speed {max_speed:.1f} m/s unusually high for {mode} mode (typical: {speed_thresholds['typical']} m/s)",
                "weight": weight
            })

        # Context-aware prolonged stop detection
        stop_duration = features.get("stop_duration", 0.0)
        stop_thresholds = self.thresholds["stop_duration"].get(terrain, self.thresholds["stop_duration"]["unknown"])
        
        if stop_duration > stop_thresholds["critical"]:
            weight = 0.8
            score += weight
            reasons.append({
                "code": "PROLONGED_STOP",
                "detail": f"Critical stop duration: {stop_duration:.1f} minutes in {terrain} terrain (critical threshold: {stop_thresholds['critical']})",
                "weight": weight
            })
        elif stop_duration > stop_thresholds["prolonged"]:
            weight = min(0.5, stop_duration / (stop_thresholds["critical"] * 0.8))
            score += weight
            reasons.append({
                "code": "PROLONGED_STOP", 
                "detail": f"Prolonged stop: {stop_duration:.1f} minutes in {terrain} terrain (threshold: {stop_thresholds['prolonged']})",
                "weight": weight
            })

        # Enhanced route deviation detection
        max_dist_to_route = features.get("max_dist_to_route", 0.0)
        avg_dist_to_route = features.get("avg_dist_to_route", 0.0)
        off_route_duration = features.get("off_route_duration", 0.0)
        off_route_percentage = features.get("off_route_percentage", 0.0)
        
        route_thresholds = self.thresholds["route_deviation"].get(terrain, self.thresholds["route_deviation"]["unknown"])
        duration_thresholds = self.thresholds["off_route_duration"].get(mode, self.thresholds["off_route_duration"]["unknown"])
        
        # Distance-based off-route detection
        if max_dist_to_route > route_thresholds["critical"]:
            weight = 0.7
            score += weight
            reasons.append({
                "code": "OFF_ROUTE",
                "detail": f"Critically off-route: {max_dist_to_route:.0f}m from planned path in {terrain} terrain (critical: {route_thresholds['critical']}m)",
                "weight": weight
            })
        elif max_dist_to_route > route_thresholds["warning"]:
            weight = min(0.4, max_dist_to_route / route_thresholds["critical"])
            score += weight
            reasons.append({
                "code": "OFF_ROUTE",
                "detail": f"Off planned route: {max_dist_to_route:.0f}m deviation in {terrain} terrain (warning: {route_thresholds['warning']}m)",
                "weight": weight
            })
        
        # Duration-based off-route detection  
        if off_route_duration > duration_thresholds["critical"]:
            weight = 0.6
            score += weight
            reasons.append({
                "code": "OFF_ROUTE",
                "detail": f"Off-route for {off_route_duration:.1f} minutes in {mode} mode (critical: {duration_thresholds['critical']} min)",
                "weight": weight
            })
        elif off_route_duration > duration_thresholds["warning"]:
            weight = min(0.3, off_route_duration / duration_thresholds["critical"])
            score += weight
            reasons.append({
                "code": "OFF_ROUTE",
                "detail": f"Off-route duration: {off_route_duration:.1f} minutes in {mode} mode (warning: {duration_thresholds['warning']} min)",
                "weight": weight
            })

        # Percentage-based off-route detection
        if off_route_percentage > 0.6:  # More than 60% of journey off-route
            weight = min(0.5, off_route_percentage * 0.8)
            score += weight
            reasons.append({
                "code": "OFF_ROUTE",
                "detail": f"Spent {off_route_percentage*100:.0f}% of journey off planned route",
                "weight": weight
            })

        return min(score, 1.0), reasons

    def _calculate_geofence_risk(self, alerts: list) -> tuple:
        if not alerts:
            return 0.0, []
        max_score = 0.0
        reasons = []
        severity_scores = {"low": 0.3, "medium": 0.6, "high": 0.9}
        for alert in alerts:
            severity = alert.get("severity", "medium")
            alert_score = severity_scores.get(severity, 0.5)
            max_score = max(max_score, alert_score)
            code_map = {"restricted": "RESTRICTED_ENTRY", "hazard": "HAZARD_ZONE", "caution": "CAUTION_ZONE"}
            reasons.append({
                "code": code_map.get(alert["type"], "GEOFENCE_VIOLATION"),
                "detail": f"Entered {alert['type']} zone: {alert.get('name', alert.get('id', 'Unknown'))}",
                "weight": alert_score
            })
        return max_score, reasons

    def _score_to_level(self, score: float) -> str:
        if score < 0.2: return "none"
        elif score < 0.4: return "low"
        elif score < 0.6: return "medium"
        elif score < 0.8: return "high"
        else: return "critical"

    def _get_recommendation(self, score: float, reasons: list) -> str:
        codes = [r["code"] for r in reasons]
        if "RESTRICTED_ENTRY" in codes: return "LEAVE_AREA"
        if "HAZARD_ZONE" in codes: return "TURN_BACK"
        if "OFF_ROUTE" in codes and score > 0.5: return "RETURN_TO_ROUTE"
        if "PROLONGED_STOP" in codes and score > 0.4: return "CHECK_STATUS"
        if score < 0.2: return "CONTINUE"
        if score < 0.6: return "SLOW_DOWN"
        return "CALL_HELP"

    def _calculate_next_check_interval(self, score: float) -> int:
        if score >= 0.8: return 15
        if score >= 0.6: return 30
        if score >= 0.4: return 60
        if score >= 0.2: return 120
        return 300
