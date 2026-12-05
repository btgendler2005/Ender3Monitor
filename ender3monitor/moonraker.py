"""Network printers running Klipper + Moonraker (e.g. the Snapmaker U1).

Two drop-in pieces, so a Moonraker printer can sit behind the same `Monitor`
as the USB/Marlin Ender:

  * `MoonrakerController` — the same interface as `printer.PrinterController`
    (status, connect, refresh_status, listen, pause/resume/cooldown/estop…),
    backed by Moonraker's HTTP API instead of a serial line. Klipper already
    knows everything the serial controller has to infer — job name, layers,
    slicer ETA, pause state, filament sensors — so there is no traffic budget
    to manage: one small status query per tick is all it costs.

  * `MoonrakerCamera` — the same interface as web.StreamCapture, fed by the
    printer's built-in camera. On the U1's stock firmware that camera is not a
    stream: it writes `monitor.jpg` into Moonraker's `camera` file root about
    every 1.5 s, but only for a little while after a client sends the
    `camera.start_monitor` JSON-RPC call over Moonraker's websocket. So this
    re-sends that wake call while frames are wanted, and polls the file.

Only the standard library plus `websockets` (already a dependency of the web
UI) is used. Every network failure degrades to "disconnected" / "no frame";
nothing here raises into the monitor.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from typing import Callable, Dict, List, Optional

from ender3monitor.printer import (
    PrinterStatus, TEMP_HISTORY_MAX_SAMPLES, TEMP_HISTORY_SECONDS,
)

HTTP_TIMEOUT = 4.0
# Idle-only polls: lifetime totals from Moonraker's job history.
TOTALS_POLL_SECONDS = 300
# Klipper's print_stats.state values that mean "a job is loaded and not over".
# "paused" counts as printing, exactly like a Marlin M600 wait does: the job
# isn't finished, so completion detection must not fire on it.
_ACTIVE_STATES = ("printing", "paused")

# Objects queried every tick. Extruder objects are added once the printer
# reports which ones it has (the U1 has four tool heads).
_BASE_OBJECTS = (
    "print_stats", "virtual_sdcard", "display_status", "pause_resume",
    "toolhead", "gcode_move", "heater_bed", "webhooks",
)


def _pause_reason(s: dict) -> Optional[str]:
    """The printer's own words about a pause, from one status snapshot.

    Klipper has no dedicated "pause reason" field; the candidates are
    `print_stats.message` (set by errors and some firmware macros),
    `display_status.message` (M117 / screen text) and, when Klipper itself is
    not ready, `webhooks.state_message`. Its "Printer is ready" text while
    ready is boilerplate, not a reason. Distinct non-empty messages are joined.
    """
    found = []
    for obj, key in (("print_stats", "message"), ("display_status", "message")):
        msg = (s.get(obj) or {}).get(key)
        if isinstance(msg, str) and msg.strip():
            found.append(msg.strip())
    wh = s.get("webhooks") or {}
    if wh.get("state") not in (None, "ready"):
        msg = wh.get("state_message")
        if isinstance(msg, str) and msg.strip():
            found.append(msg.strip())
    unique = list(dict.fromkeys(found))
    return " — ".join(unique) if unique else None


def normalize_url(url: str) -> str:
    """'10.0.0.164' / 'http://10.0.0.164/' → 'http://10.0.0.164'."""
    url = (url or "").strip().rstrip("/")
    if url and "://" not in url:
        url = "http://" + url
    return url


def _http_json(method: str, url: str, timeout: float = HTTP_TIMEOUT):
    req = urllib.request.Request(url, method=method,
                                 headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8") or "null")


class MoonrakerController:
    """Moonraker-backed printer controller. Safe to use with the printer off."""

    def __init__(self, url: str, name: str = "",
                 fetch: Optional[Callable[[str, str], dict]] = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.url = normalize_url(url)
        self.name = name
        self._fetch = fetch or (lambda method, u: _http_json(method, u))
        self._clock = clock
        self.status = PrinterStatus()
        self.status.port = self.url
        self.on_snapshot: Optional[Callable[[], None]] = None   # unused (no marker)
        self._lock = threading.Lock()
        self._extruders: List[str] = []
        self._sensors: Dict[str, str] = {}      # extruder name → sensor object
        self._objects_known = False
        self._metadata_for: Optional[str] = None
        self._metadata: dict = {}
        self._last_totals = None
        self._temp_history: deque = deque(maxlen=TEMP_HISTORY_MAX_SAMPLES)
        self._temp_history_lock = threading.Lock()
        self._self_paused = False   # we sent the pause (vs. the printer/user did)

    # ------------------------------------------------------------------ #
    # HTTP plumbing                                                        #
    # ------------------------------------------------------------------ #

    def _get(self, path: str, **params) -> dict:
        q = ("?" + urllib.parse.urlencode(params, safe=",")) if params else ""
        data = self._fetch("GET", f"{self.url}{path}{q}")
        return (data or {}).get("result") or {}

    def _post(self, path: str, **params) -> dict:
        q = ("?" + urllib.parse.urlencode(params)) if params else ""
        data = self._fetch("POST", f"{self.url}{path}{q}")
        return (data or {}).get("result") or {}

    def _fail(self, exc: Exception) -> None:
        st = self.status
        if st.connected:
            print(f"\n  [{self.name or 'MOONRAKER'}] request failed: {exc}")
        st.connected = False
        st.last_error = str(exc)
        self._objects_known = False

    # ------------------------------------------------------------------ #
    # Connection (same surface as PrinterController)                       #
    # ------------------------------------------------------------------ #

    @property
    def connected(self) -> bool:
        return self.status.connected

    def connect(self) -> bool:
        if not self.url:
            self.status.last_error = "no Moonraker URL configured"
            return False
        try:
            self._discover_objects()
            self.status.connected = True
            self.status.last_error = None
            self._poll_status()
            return self.status.connected
        except Exception as exc:
            self._fail(exc)
            return False

    def disconnect(self) -> None:
        self.status.connected = False

    def start_watchdog(self, *a, **k) -> None:   # HTTP calls carry their own timeouts
        pass

    def stop_watchdog(self) -> None:
        pass

    def commands_last_minute(self, now: Optional[float] = None) -> int:
        return 0

    def clear_runout_marker(self) -> None:
        self.status.runout_marker_seen = False

    def listen(self, duration: float, stop: Optional[threading.Event] = None,
               slice_s: float = 0.0) -> None:
        """Nothing arrives unsolicited over HTTP; just wait out the tick."""
        if stop is not None:
            stop.wait(timeout=duration)
        else:
            time.sleep(duration)

    # ------------------------------------------------------------------ #
    # Status                                                               #
    # ------------------------------------------------------------------ #

    def _discover_objects(self) -> None:
        objs = self._get("/printer/objects/list").get("objects") or []
        self._extruders = sorted(
            (o for o in objs if o == "extruder" or
             (o.startswith("extruder") and o[8:].isdigit())),
            key=lambda o: int(o[8:] or 0))
        # Filament sensors are per tool head on the U1 ("e0_filament" for
        # "extruder", "e1_filament" for "extruder1"…). Match by tool index.
        self._sensors = {}
        sensors = [o for o in objs if o.startswith(("filament_motion_sensor ",
                                                    "filament_switch_sensor "))]
        for ext in self._extruders:
            idx = ext[8:] or "0"
            for s in sensors:
                if s.split(" ", 1)[1] in (f"e{idx}_filament", f"filament{idx}",
                                          f"{ext}_filament"):
                    self._sensors[ext] = s
                    break
        if not self._sensors and len(sensors) == 1 and self._extruders:
            self._sensors[self._extruders[0]] = sensors[0]
        self._objects_known = True

    def refresh_status(self) -> None:
        if not self.status.connected:
            return
        try:
            if not self._objects_known:
                self._discover_objects()
            self._poll_status()
        except Exception as exc:
            self._fail(exc)

    def _poll_status(self) -> None:
        objs = list(_BASE_OBJECTS) + self._extruders + sorted(set(self._sensors.values()))
        result = self._get("/printer/objects/query", **{o: "" for o in objs})
        self.apply(result.get("status") or {})
        self._maybe_fetch_metadata()
        self._maybe_poll_totals()

    def apply(self, s: dict) -> None:
        """Map one Moonraker status snapshot onto PrinterStatus."""
        st = self.status
        self._last_snapshot = s
        if (s.get("webhooks") or {}).get("state") not in (None, "ready"):
            # Klipper is in shutdown/error — Moonraker is up but the printer isn't.
            st.last_error = (s.get("webhooks") or {}).get("state_message")
        ps = s.get("print_stats") or {}
        state = ps.get("state") or "standby"
        st.printing = state in _ACTIVE_STATES
        st.paused = bool((s.get("pause_resume") or {}).get("is_paused")) or state == "paused"

        # Active tool head's temperatures (the one actually printing).
        active = (s.get("toolhead") or {}).get("extruder") or "extruder"
        ext = s.get(active) or s.get("extruder") or {}
        if "temperature" in ext:
            st.nozzle_temp = round(float(ext["temperature"]), 1)
            st.nozzle_target = float(ext.get("target") or 0.0)
        bed = s.get("heater_bed") or {}
        if "temperature" in bed:
            st.bed_temp = round(float(bed["temperature"]), 1)
            st.bed_target = float(bed.get("target") or 0.0)
        self._record_temps()

        sd = s.get("virtual_sdcard") or {}
        st.file_size = sd.get("file_size") or None
        st.file_position = sd.get("file_position") or None
        filename = ps.get("filename") or None
        if st.printing:
            # display_status.progress follows the slicer's M73 when present,
            # else equals the file-byte progress.
            prog = (s.get("display_status") or {}).get("progress")
            if prog is None:
                prog = sd.get("progress")
            st.progress = max(0.0, min(1.0, float(prog))) if prog is not None else None
            dur = ps.get("print_duration")
            st.elapsed_seconds = int(dur) if dur is not None else None
            st.job_name = _display_name(filename)
            info = ps.get("info") or {}
            st.layer = info.get("current_layer") or None
            st.total_layers = (info.get("total_layer")
                               or self._metadata.get("layer_count") or None)
            if st.layer is None and st.total_layers:
                st.layer = self._layer_from_z(s)
            self._update_remaining()
        else:
            st.progress = None
            st.elapsed_seconds = None
            st.remaining_seconds = None
            st.clear_gcode_context()
            self._metadata_for = None
            self._metadata = {}
        self._job_filename = filename if st.printing else None

        gm = (s.get("gcode_move") or {}).get("gcode_position")
        pos = gm or (s.get("toolhead") or {}).get("position")
        st.z_height = round(float(pos[2]), 3) if pos and len(pos) > 2 else None
        st.z_estimated = False

        # Runout sensor of the tool head in use. Klipper reports it directly,
        # already in the right polarity.
        sensor = self._sensors.get(active)
        if sensor and sensor in s:
            st.filament_sensor_reported = True
            sens = s[sensor]
            st.filament_present = (bool(sens.get("filament_detected"))
                                   if sens.get("enabled", True) else None)
        # A pause the monitor didn't ask for is the printer waiting on a
        # person: M600, a runout, or the U1's own defect detection. The monitor
        # classifies it (runout via the sensor above, else a filament change).
        st.filament_change_pause = state == "paused" and not self._self_paused
        # Whatever the printer says about why it stopped, so the alert can
        # repeat it rather than guess (a feed error is not a color change).
        st.pause_reason = _pause_reason(s) if st.filament_change_pause else None
        if state != "paused":
            self._self_paused = False

    def _layer_from_z(self, s: dict) -> Optional[int]:
        md = self._metadata
        z = ((s.get("gcode_move") or {}).get("gcode_position") or [None] * 3)[2]
        flh, lh = md.get("first_layer_height"), md.get("layer_height")
        if z is None or not flh or not lh:
            return None
        return max(1, int(round((float(z) - flh) / lh)) + 1)

    def _update_remaining(self) -> None:
        st = self.status
        est = self._metadata.get("estimated_time")
        el = st.elapsed_seconds
        if est and el is not None and st.progress is not None:
            # Slicer total, rescaled by how the job is actually tracking once
            # there's enough progress to judge (same idea as Fluidd's "slicer").
            remaining = max(0.0, est - el)
            if st.progress > 0.05 and el > 120:
                by_progress = el / st.progress - el
                remaining = 0.5 * remaining + 0.5 * by_progress
            st.remaining_seconds = int(remaining)
            st.remaining_source = "slicer"
        elif el and st.progress and st.progress > 0.01:
            st.remaining_seconds = int(el / st.progress - el)
            st.remaining_source = "bytes"
        else:
            st.remaining_seconds = None

    def _maybe_fetch_metadata(self) -> None:
        fn = getattr(self, "_job_filename", None)
        if not fn or fn == self._metadata_for:
            return
        self._metadata_for = fn
        try:
            self._metadata = self._get("/server/files/metadata", filename=fn) or {}
        except Exception:
            self._metadata = {}
        st = self.status
        if not st.total_layers and self._metadata.get("layer_count"):
            st.total_layers = self._metadata["layer_count"]
        if st.layer is None and st.total_layers:
            st.layer = self._layer_from_z(getattr(self, "_last_snapshot", {}) or {})
        self._update_remaining()

    def _maybe_poll_totals(self) -> None:
        now = self._clock()
        if self.status.printing and self.status.lifetime_print_seconds is not None:
            return
        if self._last_totals is not None and now - self._last_totals < TOTALS_POLL_SECONDS:
            return
        self._last_totals = now
        try:
            totals = self._get("/server/history/totals").get("job_totals") or {}
            t = totals.get("total_print_time")
            if t is not None:
                self.status.lifetime_print_seconds = int(t)
        except Exception:
            pass   # history component disabled — not worth a disconnect

    def _record_temps(self) -> None:
        st = self.status
        if st.nozzle_temp is None or st.bed_temp is None:
            return
        ts = round(time.time(), 1)
        st.temps_at = ts
        with self._temp_history_lock:
            if self._temp_history and ts - self._temp_history[-1][0] < 1.0:
                self._temp_history.pop()   # back-to-back polls (e.g. on connect)
            self._temp_history.append(
                [ts, st.nozzle_temp, st.nozzle_target, st.bed_temp, st.bed_target])

    def temp_history(self, now: Optional[float] = None) -> List[list]:
        cutoff = (time.time() if now is None else now) - TEMP_HISTORY_SECONDS
        with self._temp_history_lock:
            return [list(r) for r in self._temp_history if r[0] >= cutoff]

    # ------------------------------------------------------------------ #
    # Interventions                                                        #
    # ------------------------------------------------------------------ #

    def _action(self, path: str, **params) -> bool:
        try:
            self._post(path, **params)
            return True
        except Exception as exc:
            print(f"\n  [{self.name or 'MOONRAKER'}] {path} failed: {exc}")
            self.status.last_error = str(exc)
            return False

    def pause(self) -> None:
        self._self_paused = True
        if self._action("/printer/print/pause"):
            self.status.paused = True

    def resume(self) -> None:
        if self._action("/printer/print/resume"):
            self.status.paused = False
            self._self_paused = False

    def cooldown(self) -> None:
        """Pause, then turn every heater off (all four tool heads + bed)."""
        self.pause()
        self._action("/printer/gcode/script", script="TURN_OFF_HEATERS\nM107")

    def emergency_stop(self) -> None:
        """Klipper emergency stop. Needs FIRMWARE_RESTART (or a power-cycle) after."""
        self._action("/printer/emergency_stop")

    def apply_failure_action(self, action: str) -> str:
        if not self.connected:
            return "printer not connected"
        action = (action or "pause").lower()
        if action == "cooldown":
            self.cooldown()
            return "paused and heaters off"
        if action == "estop":
            self.emergency_stop()
            return "emergency stop sent"
        self.pause()
        return "print paused"


def _display_name(filename: Optional[str]) -> Optional[str]:
    if not filename:
        return None
    name = filename.rsplit("/", 1)[-1]
    return name[:-6] if name.lower().endswith(".gcode") else name


# ─────────────────────────────────────────────────────────────────────────── #
# Built-in camera                                                             #
# ─────────────────────────────────────────────────────────────────────────── #

CAMERA_FILE = "/server/files/camera/monitor.jpg"
WAKE_INTERVAL = 8.0          # re-send camera.start_monitor this often while wanted
ACTIVE_POLL = 1.0            # fetch the JPEG this often with a viewer / analysis
IDLE_POLL = 5.0              # …and this often otherwise while awake
DEMAND_WINDOW = 10.0         # a snapshot request keeps the camera awake this long


class MoonrakerCamera:
    """Live-view/analysis frame source for a Moonraker printer's own camera.

    Mirrors the parts of web.StreamCapture the app uses, so the web layer can
    treat both the same. `keep_awake` (e.g. "is monitoring running?") is asked
    each cycle; with no viewer, no recent snapshot and nothing to monitor, the
    camera is left to go back to sleep.
    """

    def __init__(self, url: str, flip: Optional[int] = None,
                 keep_awake: Optional[Callable[[], bool]] = None,
                 quality: int = 80) -> None:
        self.url = normalize_url(url)
        self.index = -1               # no local camera index
        self.flip = flip
        self.quality = quality
        self.keep_awake = keep_awake or (lambda: False)
        self._lock = threading.Lock()
        self._jpeg: Optional[bytes] = None      # as served (flipped if needed)
        self._raw_jpeg: Optional[bytes] = None  # as fetched
        self._jpeg_ts = 0.0
        self._jpeg_seq = 0
        self._decoded = None
        self._decoded_seq = -1
        self._viewers = 0
        self._last_demand = 0.0
        self._last_wake = 0.0
        self._running = False
        self._wake = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._waiters: set = set()
        self.last_error: Optional[str] = None

    # ── lifecycle ──
    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="moonraker-camera")
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=3)

    # Kept for interface parity with StreamCapture (no local device to switch).
    def set_paused(self, paused: bool) -> None:
        pass

    def set_index(self, index: int) -> None:
        pass

    # ── demand ──
    def add_viewer(self) -> None:
        with self._lock:
            self._viewers += 1
        self._wake.set()

    def remove_viewer(self) -> None:
        with self._lock:
            self._viewers = max(0, self._viewers - 1)

    def _wanted(self) -> bool:
        if self._viewers > 0 or time.time() - self._last_demand < DEMAND_WINDOW:
            return True
        try:
            return bool(self.keep_awake())
        except Exception:
            return False

    # ── frames ──
    def latest_jpeg(self) -> Optional[bytes]:
        self._last_demand = time.time()
        self._wake.set()
        with self._lock:
            return self._jpeg

    def jpeg_seq(self) -> int:
        with self._lock:
            return self._jpeg_seq

    def jpeg_age(self) -> float:
        with self._lock:
            return time.time() - self._jpeg_ts if self._jpeg is not None else float("inf")

    async def next_jpeg(self, last_seq: int, timeout: float):
        loop = asyncio.get_running_loop()
        ev = asyncio.Event()
        waiter = (loop, ev)
        with self._lock:
            if self._jpeg_seq != last_seq and self._jpeg is not None:
                return self._jpeg_seq, self._jpeg
            self._waiters.add(waiter)
        try:
            await asyncio.wait_for(ev.wait(), timeout)
        except asyncio.TimeoutError:
            pass
        finally:
            with self._lock:
                self._waiters.discard(waiter)
        with self._lock:
            return self._jpeg_seq, self._jpeg

    def latest_frame(self):
        """Decoded BGR frame (flipped), or None. Decoded lazily — the analysis
        loop asks every few seconds, the 1080p decode is skipped otherwise."""
        import cv2
        import numpy as np
        with self._lock:
            raw, seq = self._raw_jpeg, self._jpeg_seq
            if raw is not None and seq == self._decoded_seq and self._decoded is not None:
                return self._decoded.copy()
        if raw is None:
            return None
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return None
        if self.flip is not None:
            frame = cv2.flip(frame, self.flip)
        with self._lock:
            self._decoded, self._decoded_seq = frame, seq
        return frame.copy()

    # ── worker ──
    def _send_wake(self) -> None:
        """camera.start_monitor over Moonraker's websocket (stock U1 firmware)."""
        from websockets.sync.client import connect
        ws_url = self.url.replace("http://", "ws://").replace("https://", "wss://")
        with connect(f"{ws_url}/websocket", open_timeout=HTTP_TIMEOUT,
                     close_timeout=1) as ws:
            ws.send(json.dumps({"jsonrpc": "2.0", "method": "camera.start_monitor",
                                "params": {"domain": "lan", "interval": 0},
                                "id": int(time.time() * 1000)}))

    def _fetch_jpeg(self) -> Optional[bytes]:
        req = urllib.request.Request(f"{self.url}{CAMERA_FILE}",
                                     headers={"Cache-Control": "no-cache"})
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
            data = resp.read()
        return data if data[:2] == b"\xff\xd8" else None

    def _publish(self, raw: bytes) -> None:
        served = raw
        if self.flip is not None:
            import cv2
            import numpy as np
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                ok, buf = cv2.imencode(".jpg", cv2.flip(img, self.flip),
                                       [cv2.IMWRITE_JPEG_QUALITY, self.quality])
                if ok:
                    served = buf.tobytes()
        with self._lock:
            self._raw_jpeg = raw
            self._jpeg = served
            self._jpeg_ts = time.time()
            self._jpeg_seq += 1
            waiters = list(self._waiters)
        for loop, ev in waiters:
            try:
                loop.call_soon_threadsafe(ev.set)
            except RuntimeError:
                pass

    def _loop(self) -> None:
        while self._running:
            wanted = self._wanted()
            if wanted:
                now = time.time()
                if now - self._last_wake >= WAKE_INTERVAL:
                    try:
                        self._send_wake()
                        self._last_wake = now
                        self.last_error = None
                    except Exception as exc:
                        self.last_error = f"wake failed: {exc}"
                        self._last_wake = now - WAKE_INTERVAL + 3   # retry soon
                try:
                    raw = self._fetch_jpeg()
                    with self._lock:
                        changed = raw is not None and raw != self._raw_jpeg
                    if changed:
                        self._publish(raw)
                except Exception as exc:
                    self.last_error = f"fetch failed: {exc}"
            active = self._viewers > 0 or time.time() - self._last_demand < DEMAND_WINDOW
            self._wake.wait(timeout=ACTIVE_POLL if active else IDLE_POLL)
            self._wake.clear()
