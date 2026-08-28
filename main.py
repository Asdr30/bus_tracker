"""
BARQ – Real-Time Bus Tracking  |  FastAPI Backend
==================================================
Simulates GPS bus positions across 3 routes (Patna, Bihar) and
broadcasts live updates to all connected clients via WebSocket.

No database or auth – pure in-memory simulation.

Start:
    pip install -r requirements.txt
    uvicorn main:app --reload --port 8000

Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import asyncio
import json
import math
from contextlib import asynccontextmanager
from typing import Dict, List

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import uvicorn


# ─────────────────────────────────────────────────────────────────────────────
# STATIC ROUTE DATA  (Patna, Bihar)
# ─────────────────────────────────────────────────────────────────────────────

ROUTES: Dict[str, dict] = {
    "R1": {
        "id": "R1",
        "name": "Route 1 – Patna Jn to Bailey Rd",
        "short": "Route 1",
        "color": "#E53E3E",
        "stops": [
            {"id": "R1-1", "name": "Patna Junction",      "lat": 25.5941, "lng": 85.1376},
            {"id": "R1-2", "name": "Gandhi Maidan",        "lat": 25.5990, "lng": 85.1215},
            {"id": "R1-3", "name": "Dak Bungalow Chowk",  "lat": 25.6042, "lng": 85.1142},
            {"id": "R1-4", "name": "Boring Road Chowk",   "lat": 25.6108, "lng": 85.1055},
            {"id": "R1-5", "name": "Bailey Road",         "lat": 25.6200, "lng": 85.0942},
        ],
    },
    "R2": {
        "id": "R2",
        "name": "Route 2 – Airport to Rajendra Nagar",
        "short": "Route 2",
        "color": "#3182CE",
        "stops": [
            {"id": "R2-1", "name": "Patna Airport",       "lat": 25.5913, "lng": 85.0878},
            {"id": "R2-2", "name": "Raj Bhavan",          "lat": 25.5975, "lng": 85.0974},
            {"id": "R2-3", "name": "Golghar",             "lat": 25.6021, "lng": 85.1098},
            {"id": "R2-4", "name": "Rajendra Nagar",      "lat": 25.6092, "lng": 85.1350},
        ],
    },
    "R3": {
        "id": "R3",
        "name": "Route 3 – Kankarbagh to Patna City",
        "short": "Route 3",
        "color": "#38A169",
        "stops": [
            {"id": "R3-1", "name": "Kankarbagh Terminal", "lat": 25.5810, "lng": 85.1452},
            {"id": "R3-2", "name": "Boring Canal Road",   "lat": 25.5895, "lng": 85.1360},
            {"id": "R3-3", "name": "Exhibition Road",     "lat": 25.5972, "lng": 85.1290},
            {"id": "R3-4", "name": "Patna City Stand",   "lat": 25.6025, "lng": 85.1568},
        ],
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# BUS SIMULATION
# ─────────────────────────────────────────────────────────────────────────────

# 1 km/h expressed as degrees-per-second (1° lat ≈ 111 km)
_KMH_TO_DEG_PER_SEC = 1.0 / (111.0 * 3600.0)


def _seg_len(stops: list, idx: int) -> float:
    """Euclidean length of segment idx in degrees."""
    a, b = stops[idx], stops[idx + 1]
    return math.hypot(b["lat"] - a["lat"], b["lng"] - a["lng"])


def _fmt_eta(secs: int) -> str:
    secs = max(0, secs)
    if secs < 60:
        return f"{secs} sec"
    m, s = divmod(secs, 60)
    if m < 60:
        return f"{m} min" + (f" {s} sec" if s else "")
    h, m = divmod(m, 60)
    return f"{h} hr {m} min"


class Bus:
    """Single bus entity – advances along its route each simulation tick."""

    def __init__(
        self,
        bus_id: str,
        number: str,
        route_id: str,
        seg: int,
        progress: float,
        passengers: int,
        speed_kmh: float,
    ):
        self.id = bus_id
        self.number = number
        self.route_id = route_id
        self.seg = seg            # current segment index  (0 … n_segs-1)
        self.progress = progress  # position within segment (0.0 … 1.0)
        self.passengers = passengers
        self.capacity = 50
        self.speed_kmh = speed_kmh
        self.lat = 0.0
        self.lng = 0.0
        self._resync()

    # ── helpers ──────────────────────────────────────────────────────────────

    @property
    def stops(self) -> list:
        return ROUTES[self.route_id]["stops"]

    @property
    def n_segs(self) -> int:
        return len(self.stops) - 1

    def _resync(self):
        """Recompute lat/lng from segment index + progress."""
        a = self.stops[self.seg]
        b = self.stops[self.seg + 1]
        self.lat = a["lat"] + (b["lat"] - a["lat"]) * self.progress
        self.lng = a["lng"] + (b["lng"] - a["lng"]) * self.progress

    # ── simulation ───────────────────────────────────────────────────────────

    def advance(self, dt_sec: float):
        """Move the bus forward by dt_sec seconds of travel time."""
        dist = self.speed_kmh * _KMH_TO_DEG_PER_SEC * dt_sec

        while dist > 0:
            sl = _seg_len(self.stops, self.seg)
            remain = sl * (1.0 - self.progress)

            if dist < remain:
                self.progress += dist / sl
                break

            # Crossed into next segment
            dist -= remain
            self.seg = (self.seg + 1) % self.n_segs
            self.progress = 0.0

            # Vary passenger count at each stop boundary
            delta = (hash(f"{self.id}-{self.seg}") % 13) - 6
            self.passengers = max(3, min(self.capacity, self.passengers + delta))

        self._resync()

    # ── ETA calculation ──────────────────────────────────────────────────────

    def upcoming_etas(self) -> List[dict]:
        """Return ETA in seconds to each remaining stop on the current trip."""
        spd = self.speed_kmh * _KMH_TO_DEG_PER_SEC
        stops = self.stops
        result: List[dict] = []

        # Time to end of current segment (next stop)
        t = (_seg_len(stops, self.seg) * (1.0 - self.progress)) / spd
        next_idx = self.seg + 1
        result.append({
            "stop_id":   stops[next_idx]["id"],
            "stop_name": stops[next_idx]["name"],
            "eta_secs":  int(t),
            "eta_text":  _fmt_eta(int(t)),
        })

        # All subsequent stops
        for i in range(next_idx + 1, len(stops)):
            t += _seg_len(stops, i - 1) / spd
            result.append({
                "stop_id":   stops[i]["id"],
                "stop_name": stops[i]["name"],
                "eta_secs":  int(t),
                "eta_text":  _fmt_eta(int(t)),
            })

        return result

    # ── serialise ────────────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return {
            "id":          self.id,
            "number":      self.number,
            "route_id":    self.route_id,
            "lat":         round(self.lat, 7),
            "lng":         round(self.lng, 7),
            "speed_kmh":   self.speed_kmh,
            "passengers":  self.passengers,
            "capacity":    self.capacity,
            "occupancy":   round(self.passengers / self.capacity * 100),
            "etas":        self.upcoming_etas(),
        }


# Initial fleet – 2 buses per route, staggered along the route
BUSES: Dict[str, Bus] = {
    "BUS-101": Bus("BUS-101", "PB-101", "R1", 0, 0.10, 22, 28),
    "BUS-102": Bus("BUS-102", "PB-102", "R1", 2, 0.60, 38, 32),
    "BUS-201": Bus("BUS-201", "PB-201", "R2", 0, 0.40, 15, 35),
    "BUS-202": Bus("BUS-202", "PB-202", "R2", 1, 0.80, 42, 25),
    "BUS-301": Bus("BUS-301", "PB-301", "R3", 0, 0.70, 27, 30),
    "BUS-302": Bus("BUS-302", "PB-302", "R3", 2, 0.20, 10, 22),
}


# ─────────────────────────────────────────────────────────────────────────────
# WebSocket CONNECTION MANAGER
# ─────────────────────────────────────────────────────────────────────────────

class ConnectionManager:
    def __init__(self):
        self._sockets: List[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self._sockets.append(ws)

    def disconnect(self, ws: WebSocket):
        if ws in self._sockets:
            self._sockets.remove(ws)

    async def broadcast(self, payload: dict):
        text = json.dumps(payload)
        dead: List[WebSocket] = []
        for ws in self._sockets:
            try:
                await ws.send_text(text)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


_mgr = ConnectionManager()

# ─────────────────────────────────────────────────────────────────────────────
# BACKGROUND SIMULATION TASK
# ─────────────────────────────────────────────────────────────────────────────

TICK = 2.0  # seconds between position updates


async def _simulation_loop():
    """Advance all buses every TICK seconds and broadcast new positions."""
    while True:
        await asyncio.sleep(TICK)
        for bus in BUSES.values():
            bus.advance(TICK)
        await _mgr.broadcast({
            "type":  "bus_update",
            "buses": [b.to_dict() for b in BUSES.values()],
        })


@asynccontextmanager
async def lifespan(_app: FastAPI):
    task = asyncio.create_task(_simulation_loop())
    yield
    task.cancel()


# ─────────────────────────────────────────────────────────────────────────────
# APP
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="BARQ – Real-Time Bus Tracking API",
    description="SIH 2025 – Tier-2 city bus tracking backend (simulated GPS).",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── REST endpoints ────────────────────────────────────────────────────────────
@app.get("/", summary="Serve Frontend Application")
def serve_frontend():
    return FileResponse("index.html")

@app.get("/api/routes", summary="All routes with stops")
def get_routes():
    return {"routes": list(ROUTES.values())}


@app.get("/api/buses", summary="Live snapshot of all buses")
def get_all_buses():
    return {"buses": [b.to_dict() for b in BUSES.values()]}


@app.get("/api/buses/{bus_id}", summary="Single bus details")
def get_bus(bus_id: str):
    bus = BUSES.get(bus_id)
    return bus.to_dict() if bus else {"error": "Bus not found"}


@app.get("/api/buses/{bus_id}/eta", summary="Upcoming stop ETAs for one bus")
def get_eta(bus_id: str):
    bus = BUSES.get(bus_id)
    if not bus:
        return {"error": "Bus not found"}
    return {
        "bus_id":   bus_id,
        "number":   bus.number,
        "route_id": bus.route_id,
        "etas":     bus.upcoming_etas(),
    }


# ── WebSocket ─────────────────────────────────────────────────────────────────

@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    """
    Clients connect here for real-time bus updates.
    On connect: full initial snapshot (routes + buses).
    Every 2 s:  bus_update with new positions + ETAs.
    """
    await _mgr.connect(ws)
    # Send full state immediately so the UI renders without waiting
    await ws.send_text(json.dumps({
        "type":   "initial",
        "routes": list(ROUTES.values()),
        "buses":  [b.to_dict() for b in BUSES.values()],
    }))
    try:
        while True:
            await ws.receive_text()   # keep-alive ping/pong
    except WebSocketDisconnect:
        _mgr.disconnect(ws)


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)