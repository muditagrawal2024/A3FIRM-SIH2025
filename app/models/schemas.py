from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from datetime import datetime

class GPSFix(BaseModel):
    t: datetime
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    speed_mps: Optional[float] = None
    bearing_deg: Optional[float] = Field(None, ge=0, le=360)

class Device(BaseModel):
    platform: Literal["android", "ios", "web", "unknown"] = "unknown"
    gps_accuracy_m: Optional[float] = None
    battery_pct: Optional[int] = Field(None, ge=0, le=100)

class Context(BaseModel):
    network: Literal["online", "offline", "degraded"] = "online"
    terrain: Literal["urban", "rural", "mountain", "forest", "coastal", "unknown"] = "unknown"
    mode: Literal["walk", "trek", "drive", "unknown"] = "unknown"

class TimeStamps(BaseModel):
    sent_at: datetime

class RiskRequest(BaseModel):
    request_id: str
    tourist_id: str
    device: Device
    timestamps: TimeStamps
    gps_fixes: List[GPSFix]
    context: Optional[Context] = None


class RiskReason(BaseModel):
    code: str
    detail: str
    weight: float = Field(ge=0, le=1)

class RiskResponse(BaseModel):
    request_id: str
    tourist_id: str
    evaluated_at: datetime
    risk: dict  # score, level, reasons, recommendation, next_check_secs
    geofence_triggers: List[dict] = []
    telemetry: dict
