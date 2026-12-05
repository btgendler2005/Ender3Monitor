"""Network printers over Moonraker (Snapmaker U1) and multi-printer wiring."""
import json
import sys
import urllib.parse
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ender3monitor.config import Config, parse_network_printers, slugify
from ender3monitor.moonraker import MoonrakerController, normalize_url

# Shapes copied from a real U1 (Moonraker 1.3.0, four tool heads).
OBJECTS = ["webhooks", "print_stats", "virtual_sdcard", "pause_resume", "display_status",
           "toolhead", "gcode_move", "heater_bed", "extruder", "extruder1", "extruder2",
           "extruder3", "filament_motion_sensor e0_filament",
           "filament_motion_sensor e1_filament", "filament_motion_sensor e2_filament",
           "filament_motion_sensor e3_filament", "gcode_macro M600"]


def status(state="printing", progress=0.4, duration=3600.0, active="extruder1",
           detected=True, paused=False, layer=None, total=None, z=12.4):
    s = {
        "webhooks": {"state": "ready"},
        "print_stats": {"filename": "sub/Dragon_Textured_PLA.gcode", "state": state,
                        "print_duration": duration,
                        "info": {"current_layer": layer, "total_layer": total}},
        "virtual_sdcard": {"progress": progress, "file_position": 5000, "file_size": 12500},
        "display_status": {"progress": progress},
        "pause_resume": {"is_paused": paused},
        "toolhead": {"extruder": active, "position": [1, 2, z, 0]},
        "gcode_move": {"gcode_position": [1, 2, z, 0]},
        "heater_bed": {"temperature": 60.04, "target": 60.0},
        "extruder": {"temperature": 150.0, "target": 150.0},
        "extruder1": {"temperature": 219.6, "target": 220.0},
        "extruder2": {"temperature": 24.0, "target": 0.0},
        "extruder3": {"temperature": 24.0, "target": 0.0},
    }
    for i in range(4):
        s[f"filament_motion_sensor e{i}_filament"] = {"filament_detected": True, "enabled": True}
    s["filament_motion_sensor e1_filament"]["filament_detected"] = detected
    return s


class FakeMoonraker:
    def __init__(self):
        self.status = status()
        self.metadata = {"estimated_time": 10000, "layer_count": 250,
                         "first_layer_height": 0.2, "layer_height": 0.2}
        self.calls = []
        self.down = False

    def __call__(self, method, url):
        self.calls.append((method, url))
        if self.down:
            raise OSError("host unreachable")
        path = urllib.parse.urlparse(url).path
        if path == "/printer/objects/list":
            return {"result": {"objects": OBJECTS}}
        if path == "/printer/objects/query":
            return {"result": {"status": self.status}}
        if path == "/server/files/metadata":
            return {"result": self.metadata}
        if path == "/server/history/totals":
            return {"result": {"job_totals": {"total_print_time": 11494.4}}}
        return {"result": "ok"}


@pytest.fixture
def u1():
    fake = FakeMoonraker()
    c = MoonrakerController("10.0.0.164", name="U1", fetch=fake)
    assert c.connect()
    return c, fake


def test_normalize_url():
    assert normalize_url("10.0.0.164") == "http://10.0.0.164"
    assert normalize_url(" http://u1.local:7125/ ") == "http://u1.local:7125"


def test_maps_a_running_print(u1):
    c, _ = u1
    st = c.status
    assert st.connected and st.printing and not st.paused
    # Temperatures follow the tool head that is actually printing.
    assert (st.nozzle_temp, st.nozzle_target) == (219.6, 220.0)
    assert (st.bed_temp, st.bed_target) == (60.0, 60.0)
    assert st.progress == pytest.approx(0.4)
    assert st.elapsed_seconds == 3600
    assert st.job_name == "Dragon_Textured_PLA"
    assert st.z_height == pytest.approx(12.4)
    # No SET_PRINT_STATS_INFO from the slicer → layer from Z and the metadata.
    assert st.total_layers == 250
    assert st.layer == 62
    assert st.remaining_source == "slicer"
    assert st.remaining_seconds is not None and 0 < st.remaining_seconds < 10000
    assert st.lifetime_print_seconds == 11494
    assert st.filament_present is True and st.filament_sensor_reported


def test_slicer_layer_info_wins(u1):
    c, fake = u1
    fake.status = status(layer=40, total=300)
    c.refresh_status()
    assert (c.status.layer, c.status.total_layers) == (40, 300)


def test_pause_by_printer_reads_as_waiting_on_user(u1):
    c, fake = u1
    fake.status = status(state="paused", paused=True)
    c.refresh_status()
    st = c.status
    assert st.printing          # a paused job is not a finished job
    assert st.paused and st.filament_change_pause


def test_our_own_pause_is_not_a_filament_change(u1):
    c, fake = u1
    c.pause()
    assert ("POST", "http://10.0.0.164/printer/print/pause") in fake.calls
    fake.status = status(state="paused", paused=True)
    c.refresh_status()
    assert c.status.paused and not c.status.filament_change_pause
    c.resume()
    fake.status = status()
    c.refresh_status()
    assert not c.status.paused


def test_runout_sensor_of_active_tool(u1):
    c, fake = u1
    fake.status = status(state="paused", paused=True, detected=False)
    c.refresh_status()
    assert c.status.filament_present is False


def test_job_end_clears_progress(u1):
    c, fake = u1
    fake.status = status(state="complete", progress=1.0)
    c.refresh_status()
    st = c.status
    assert not st.printing
    assert st.progress is None and st.job_name is None and st.layer is None


def test_cooldown_and_estop(u1):
    c, fake = u1
    c.cooldown()
    paths = [u for _, u in fake.calls]
    assert any(u.endswith("/printer/print/pause") for u in paths)
    assert any("/printer/gcode/script" in u and "TURN_OFF_HEATERS" in urllib.parse.unquote(u)
               for u in paths)
    c.emergency_stop()
    assert fake.calls[-1] == ("POST", "http://10.0.0.164/printer/emergency_stop")
    assert c.apply_failure_action("pause") == "print paused"


def test_unreachable_printer_disconnects_and_recovers(u1):
    c, fake = u1
    fake.down = True
    c.refresh_status()
    assert not c.connected and "unreachable" in c.status.last_error
    assert c.apply_failure_action("pause") == "printer not connected"
    fake.down = False
    assert c.connect() and c.connected


def test_temp_history_dedupes_back_to_back_polls(u1):
    c, _ = u1
    c.refresh_status()
    c.refresh_status()
    rows = c.temp_history()
    assert len(rows) == 1 and rows[0][1] == 219.6


# ── config ──

def test_parse_network_printers():
    assert parse_network_printers("Snapmaker U1=10.0.0.164, 10.0.0.9 ,") == [
        ("Snapmaker U1", "10.0.0.164"), ("10.0.0.9", "10.0.0.9")]
    assert slugify("Snapmaker U1") == "snapmaker-u1"


def test_printer_configs_isolate_network_printer_data(monkeypatch):
    monkeypatch.setenv("ANALYZER_BACKEND", "ollama")
    monkeypatch.setenv("PRINTER_NAME", "Ender 3")
    monkeypatch.setenv("PRINTER_PORT", "/dev/cu.usbserial-1")
    monkeypatch.setenv("MOONRAKER_PRINTERS", "Snapmaker U1=10.0.0.164")
    cfgs = Config.from_env().printer_configs()
    assert [c.printer_id for c in cfgs] == ["ender-3", "snapmaker-u1"]
    main, u1 = cfgs
    assert not main.is_network and main.data_dir == ""
    assert u1.is_network and u1.moonraker_url == "10.0.0.164"
    assert u1.printer_port == ""                  # never touches the Ender's USB port
    assert u1.gcode_volume_root == ""             # no SD-card indexing
    assert Path(u1.data_dir).name == "snapmaker-u1"
    assert Path(u1.timelapse_dir).parent == Path(u1.data_dir)
    assert u1.anthropic_api_key == main.anthropic_api_key


# ── web: requests are routed to the selected printer ──

def test_web_routes_by_printer_param(monkeypatch):
    import web

    class _Mon:
        def __init__(self, name):
            self.name = name

    a, b = _Mon("a"), _Mon("b")
    monkeypatch.setattr(web, "_slots", {
        "ender-3": web._Slot("ender-3", "Ender 3", a, None),
        "snapmaker-u1": web._Slot("snapmaker-u1", "Snapmaker U1", b, None, network=True),
    })
    assert web._slot().monitor is a                      # default = primary
    assert web._slot("snapmaker-u1").monitor is b
    assert web._slot("nope").monitor is a                # unknown id → primary
    assert web._tg_match_slot("u1").id == "snapmaker-u1"
    assert web._tg_match_slot("ender").id == "ender-3"


def test_camera_never_wakes_over_another_client(monkeypatch):
    """The Snapmaker app drives monitor.jpg itself; re-sending start_monitor
    underneath it kicks the app off. Only wake when wanted AND frames are stale."""
    from ender3monitor import moonraker as mr
    cam = mr.MoonrakerCamera("10.0.0.1", keep_awake=lambda: False)
    now = 1_000_000.0
    # Nobody wants frames: never wake, even with a stale file.
    assert not cam._should_wake(now)
    cam.add_viewer()
    # Fresh frames from another client (the app): leave the camera alone.
    cam._last_new_frame = now - 2
    assert not cam._should_wake(now)
    # Stale and wanted: wake — but not again inside WAKE_INTERVAL.
    cam._last_new_frame = now - mr.STALE_AFTER - 1
    assert cam._should_wake(now)
    cam._last_wake = now
    assert not cam._should_wake(now + mr.WAKE_INTERVAL - 1)
    assert cam._should_wake(now + mr.WAKE_INTERVAL + 1)

