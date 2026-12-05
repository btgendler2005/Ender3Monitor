# Ender3Monitor

[![CI](https://github.com/btgendler2005/Ender3Monitor/actions/workflows/ci.yml/badge.svg)](https://github.com/btgendler2005/Ender3Monitor/actions/workflows/ci.yml)

A 3D print failure detection system that watches your printer through a USB webcam, uses AI vision to spot problems in real time, fires email alerts when something goes wrong, and records a timelapse of every print.

Supports two AI backends: **Claude** (Anthropic API) and **llava:7b** (Ollama, free, runs locally on your machine).

---

## Features

- **Live failure detection** — analyzes a frame on a configurable interval (default 60s; the main cost dial)
- **Detects six failure types** — spaghetti/stringing, layer shifts, bed detachment, stopped extrusion, nozzle collisions, and warping
- **Frame pre-validation** — OpenCV checks brightness, contrast, and edge density before sending to AI; rejects dark, covered, or off-target frames without burning API calls
- **Print completion detection** — uses the printer's own status over USB when available (stops exactly when the print finishes); falls back to camera stillness (4 consecutive still frames) when no printer is connected
- **Printer control over USB** — live nozzle/bed temps, print progress and time remaining, auto-pause/cooldown on a confirmed failure, and manual pause/resume/cooldown/e-stop from the dashboard
- **Slicer-aware status** — indexes your sliced G-code while the SD card is mounted, then follows the print through it: real layer numbers (`layer 340/1219`), the feature being printed right now, and an ETA from the slicer's own time curve instead of a byte-percentage guess. Also tells the AI when it's looking at a bridge or overhang, so expected sag stops reading as a failure. Falls back to the old behaviour whenever no file matches — see [Slicer-aware status](#slicer-aware-status)
- **M600 color-change alerts** — detects when the printer pauses mid-print for an embedded filament/color change and pushes a notification, independent of whether AI monitoring is running; suppresses false failure flags while parked waiting for the swap. With a G-code index it also warns *ahead* of time ("color change in ~12 min")
- **Filament runout alerts** — pushes an alert (Telegram/ntfy/Discord) the moment a print stops for filament, telling you the layer it stopped on and how much was left. Reads the runout sensor directly over USB and calibrates its polarity itself, and on firmware that reports nothing it still catches the runout by spotting a pause the sliced file never asked for — see [Filament runout detection](#filament-runout-detection)
- **Hands-off start** — auto-starts monitoring when the printer begins a print (USB), and gates warmup on real signals (waits until printing has started and heaters are at target) instead of a fixed timer; falls back to a timer without USB
- **First-layer inspection** — analyzes more frequently with an adhesion/squish focus during the failure-prone first layer (uses USB Z height)
- **Layer-synced timelapse** — captures one frame per layer (via USB Z) for a smooth, consistent timelapse; falls back to time-based without USB
- **Head-parked timelapse** — add a few lines to your slicer and every frame is taken with the head parked in the same spot, so the video shows the part growing instead of the head jumping around (see [Smooth timelapses](#smooth-timelapses))
- **Auto completion report** — on finish, sends stats + final photo + the timelapse video to Telegram
- **Interactive Telegram bot** — two-way control and `/ask` natural-language questions about the live print ("is the first layer sticking?")
- **Maintenance tracking** — cumulative print hours with upkeep reminders and a "possible clog" heads-up when stopped-extrusion recurs
- **Push notifications** — instant phone alerts via ntfy, Discord, or Telegram
- **Email alerts** — SMTP notification with failure type, confidence score, and attached snapshot
- **Web UI** — clean dark-theme dashboard at `http://localhost:8080`; start/stop monitoring, live camera feed, confidence gauge, AI observations, and event log
- **CLI** — terminal interface with live status line if you prefer to run headless
- **Prometheus metrics** — `/metrics` endpoint for frames analyzed, failure counts by type, and confidence score trends
- **Grafana dashboard** — pre-built JSON ready to import
- **Timelapse** — saves a frame every 30 seconds and compiles to a downloadable MP4 on demand
- **Social-ready timelapse** — pick an aspect ratio (9:16 Reels/Stories, 4:5 IG feed, 1:1, or native) for the compiled timelapse, with a blurred-fill / letterbox / crop mode and an optional burn-in caption (print time, filament, date). The live view and AI detection always use the full frame. All in the ⚙ settings panel
- **Network printers (Snapmaker U1 / Klipper)** — add a Moonraker printer by IP and it appears as its own tab in the same dashboard, with its built-in camera as the live view and AI feed, plus temps, layers, slicer ETA, filament sensors, pause/resume/cooldown/e-stop and alerts. See [Network printers](#network-printers-snapmaker-u1--klipper)
- **Multi-camera support** — auto-detects cameras, opens Preview snapshots so you can visually identify which index maps to your printer

---

## Screenshots

![Ender3Monitor dashboard](docs/dashboard.png)

*Web dashboard — live camera feed, confidence gauge, AI observation, and event log*

![Live camera feed](docs/screenshot-monitoring.jpg)

*Live camera snapshot showing an active print in progress*

---

## Requirements

- Python 3.11+
- A USB webcam aimed at your printer
- One of:
  - [Anthropic API key](https://console.anthropic.com/) (Claude cloud backend)
  - [Ollama](https://ollama.com) running locally (free, no API key)
- An SMTP-capable email account for alerts (optional — Gmail works well)
- Prometheus + Grafana (optional — for the metrics dashboard)

---

## Installation

```bash
git clone https://github.com/btgendler2005/Ender3Monitor.git
cd Ender3Monitor
pip install -r requirements.txt
```

---

## Configuration

There are two layers:

- **`.env`** — secrets and bootstrap (API keys, SMTP/Telegram credentials, ports,
  dashboard login, AI backend, printer port). Copy the example and fill it in:
  ```bash
  cp .env.example .env
  ```
- **Settings panel** (the ⚙ in the dashboard header) — the day-to-day operational
  tunables (analysis interval, alert threshold, auto-start/pause, timelapse mode
  and retention, maintenance reminder, camera flip). These persist to an
  app-owned `settings.json` and most apply **live, no restart**. They're edited
  only through the validated UI/API — secrets are never exposed there.

> **Lock down the dashboard.** Set `WEB_USERNAME` / `WEB_PASSWORD` in `.env`. They
> gate the whole dashboard *including* printer controls (pause / e-stop / heaters)
> and the settings panel. Without them, anyone on your network has full control.

| Variable | Default | Description |
|---|---|---|
| `ANALYZER_BACKEND` | `anthropic` | `anthropic` or `ollama` |
| `ANTHROPIC_API_KEY` | — | Required when using the Anthropic backend |
| `ANTHROPIC_MODEL` | `claude-sonnet-4-6` | Claude model to use |
| `OLLAMA_MODEL` | `llava:7b` | Ollama vision model |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server URL |
| `SMTP_HOST` | `smtp.gmail.com` | SMTP server |
| `SMTP_PORT` | `587` | SMTP port |
| `SMTP_USERNAME` | — | Email login |
| `SMTP_PASSWORD` | — | Email password or App Password |
| `SMTP_SENDER` | — | From address |
| `SMTP_RECIPIENT` | — | Where to send alerts |
| `CAMERA_INDEX` | `-1` | Camera to use; `-1` = prompt at startup |
| `WEB_USERNAME` / `WEB_PASSWORD` | — | Dashboard login (Basic Auth). **Recommended** — gates printer controls. Empty = open on the LAN |
| `CONFIDENCE_THRESHOLD` | `0.70` | Alert when confidence ≥ this value |
| `CAPTURE_INTERVAL_SECONDS` | `300` | Seconds between AI analyses — main cost dial (30≈$1/hr, 60≈$0.48/hr, 300≈$0.10/hr) |
| `FIRST_LAYER_INTERVAL_SECONDS` | `60` | Tighter analysis cadence while on the first layer |
| `FIRST_LAYER_MAX_Z_MM` | `0.6` | Z height (mm) at/under which it's treated as the first layer |
| `AUTO_START_ON_PRINT` | `true` | Auto-start monitoring when the printer begins a print (USB); toggle in UI/Telegram |
| `TIMELAPSE_MODE` | `auto` | `auto` (layer-synced when USB Z available, else time), `layer`, or `time` |
| `MAINTENANCE_REMINDER_HOURS` | `250` | Push an upkeep reminder every N print-hours |
| `METRICS_PORT` | `8000` | Prometheus metrics port |
| `TIMELAPSE_DIR` | `timelapse_frames` | Where to save timelapse frames |
| `TIMELAPSE_MAX_SESSIONS` | `20` | Keep at most this many recent print folders (older pruned) |
| `TIMELAPSE_RETENTION_DAYS` | `30` | Also delete timelapse folders/MP4s older than this |
| `TIMELAPSE_DELETE_FRAMES_AFTER_COMPILE` | `false` | Drop a session's JPEGs once compiled to MP4 |
| `GCODE_VOLUME_ROOT` | `/Volumes` | Where removable media mounts; volumes appearing here are indexed. Blank = off |
| `GCODE_WATCH_PATHS` | — | Extra folders of `.gcode` to index, comma-separated |
| `GCODE_INDEX_DIR` | `gcode_index` | Where per-file indexes are cached |
| `PRINTER_NAME` | `Ender 3` | Name of the USB printer (its dashboard tab, alert prefix) |
| `MOONRAKER_PRINTERS` | — | Network printers to monitor alongside it, `Name=host` comma-separated, e.g. `Snapmaker U1=10.0.0.164` |

---

## Slicer-aware status

By default the monitor knows a byte percentage and a Z height, and nothing about
*what* is being printed. This closes that gap without changing how you print.

**The problem.** Prints run from the SD card, so the host never sees the G-code.
`M27` returns `SD printing byte 5231227/11973483` — and bytes are not time. On a
real 13h dragon-wing print, byte-percentage runs up to 9 points ahead of actual
time progress, worth **~75 minutes of ETA error** at the midpoint.

**How it works.** The file passes through this machine once, at export time,
while the SD card is mounted. The monitor indexes it then and keeps only the
index — about 30 KB standing in for a 118 MB lithophane. Hours later, the total
byte count in that `M27` reply identifies which file you picked on the printer's
LCD, with no upload and nothing to configure per print.

You get:

- **Real layer numbers** — `layer 340/1219`, read from `;LAYER_CHANGE` markers
- **A proper ETA** — from the slicer's own `M73` curve, or a built-in move-timing
  model, continuously rescaled against elapsed time
- **The active feature** — `Outer wall`, `Bridge`, `Sparse infill`
- **Color changes ahead of time** — "color change in ~12 min" from embedded `M600`
- **Fewer false alarms** — the AI is told when it's looking at a bridge or
  overhang, where sagging is expected rather than a failure

**Setup.** Nothing, if you export to the SD card. Turn it on or off with
**Slicer-aware status** in the ⚙ settings panel. If you export to a folder on
disk first, point `GCODE_WATCH_PATHS` at it.

**For the best ETA**, uncheck **Disable set remaining print time** in Orca —
*Printer Settings → Basic information → Advanced* (requires Advanced mode). Orca
then emits `M73` lines carrying its own acceleration-aware estimate, which beats
the built-in model. Verify with `grep -c "^M73" yourfile.gcode`. Note this is a
**printer** setting, so save the printer preset afterwards.

> Enabling Orca's **Verbose G-code** does *not* help and is not needed. It only
> appends prose to individual moves; every marker used here is present in a
> stock export, and comments never reach the host over USB anyway.

**When it can't match a file** — indexed on another machine, or the monitor
wasn't running at export — everything falls back to the byte-percentage status
that predates this. The match is also cross-checked against the live Z height
and dropped if they disagree, so a wrong file degrades rather than misreports.

---

## Filament runout detection

A runout sensor stops the print — but it does not tell *you*. This turns that
into a push notification naming the layer it died on, so a spool that runs out
at 2am isn't discovered at 9am with a cold, half-finished part on the bed.

**Why this is harder than it looks.** Marlin answers a runout by running
`FILAMENT_RUNOUT_SCRIPT`, which is `M600` by default. That is the *same* command
an embedded color change uses, so over USB the two events are indistinguishable:
both just park the head and block waiting on the user, repeating
`echo:busy: paused for user` until someone intervenes. There is no "filament ran
out" reply to poll for.

So three signals are used, strongest first:

1. **The sensor itself**, read over `M119` — Marlin reports the runout switch
   alongside the endstops (`filament: open` / `Filament: TRIGGERED`) whenever one
   is configured. This is the only unambiguous signal, and the only one that
   catches a runout before the firmware reacts to it. **Off during prints by
   default:** on printers with a BLTouch/CR Touch probe (the V3 SE has one)
   each `M119` blocks motion planning for about 1.3 s and causes a visible
   stall. Set `PRINTER_RUNOUT_SENSOR_POLL_SECONDS=30` to turn it back on;
   otherwise signal 3 still catches the firmware's own runout pause.
2. **An explicit announcement** from the firmware — a host action or prompt
   (`//action:out_of_filament`, `//action:prompt_begin FilamentRunout`). Only
   host-handled configurations (`M412 H1`, `ACTION_ON_FILAMENT_RUNOUT`) emit one.
3. **A pause nothing in the file asked for.** This is the fallback that carries
   stock firmware. When the G-code index has matched the running file, it already
   knows where every embedded `M600` sits. If the printer is blocked waiting on
   the user and there is no `M600` near the current byte offset, nothing in the
   print asked for this pause — so the filament ran out.

**Which polarity means "loaded" is not assumed.** `FIL_RUNOUT_STATE` is a
build-time choice and the switch can be wired either way, so `TRIGGERED` means
*filament present* on some machines and *filament absent* on others. Guessing
would mean either silence on a real runout or an alert on every healthy print,
depending on the machine. Instead the polarity is calibrated: while a print is
genuinely running and not parked waiting on the user, filament is by definition
threaded through the sensor, so whatever it reads then is the loaded state. Until
that baseline is established the reading is reported as unknown, never as a
runout.

**Setup.** Nothing — it works off the USB connection you already have for temps
and progress. Turn it off with **Filament runout alert** in the ⚙ settings panel.
No firmware changes, and nothing is ever sent to the printer beyond the read-only
`M119` query.

**Limits, stated plainly:**

- Signal 3 needs a matched G-code index. Without one, a runout pause is reported
  as a color change exactly as it was before — a wrong "your filament ran out" on
  every multi-color print would be the worse failure, so the ambiguous case is
  left alone rather than guessed at.
- Firmware that reports no `filament:` line in `M119` has no sensor the host can
  see; detection then rests on signals 2 and 3.
- The alert is a notification only. It does not resume the print or touch the
  heaters, which stay at temperature — so a long unattended runout still ends in
  a cold-weld seam or an oozing nozzle. Act on the alert.

---

## Network printers (Snapmaker U1 / Klipper)

Printers running Klipper with Moonraker — the Snapmaker U1 out of the box —
are monitored over Wi-Fi, side by side with the USB printer, in one dashboard:

```env
MOONRAKER_PRINTERS=Snapmaker U1=10.0.0.164
```

Restart, and a printer switcher appears in the dashboard header (its own row on
a phone). Each tab is a fully separate monitor — its own AI session, alerts,
auto-start, timelapse, print history, maintenance hours and ⚙ settings (kept in
`printers/<id>/`). The USB printer keeps the files it always used.

**What comes over the network.** Klipper already knows what the serial
controller has to infer, so nothing needs indexing or polling budgets:
temperatures of the tool head that is printing, the job name, layer `n/N`,
progress, a slicer-based ETA (from the file's metadata, rescaled to how the
print is actually tracking), Z, lifetime print hours, and the runout sensor of
the active tool head. Pause / Resume / Cooldown / E-Stop and the auto-pause on a
confirmed failure all work; Cooldown turns off every tool head and the bed.

**The built-in camera.** On stock U1 firmware the camera isn't a stream: it
writes a still to Moonraker's `camera` folder about every 1.5 s, but only for a
short while after it's woken. The monitor only reads that still. It wakes the
camera itself (the `camera.start_monitor` call on Moonraker's websocket) only
when you're watching the tab or AI monitoring is running **and** nothing else is
already driving the camera — so it never talks over the Snapmaker app or Orca,
and shows their frames when they're open. Expect ~1 fps in the live view. A
page opened cold takes a few seconds to show the first frame.

**AI monitoring is opt-in on network printers.** The U1 runs its own print
failure detection, so the monitor's AI analysis (which spends Anthropic tokens)
does not auto-start with each U1 print. Start it from the tab, or turn on
"auto-start on print" in that printer's settings, if you want both.

**Pauses.** A pause the monitor didn't send is reported as the printer waiting
on you (filament change, the U1's own detection, or a pause from its screen). If
the active tool head's runout sensor reads empty, it's reported as a filament
runout instead.

**Telegram** commands take an optional printer name first — `/pause u1`,
`/snapshot ender`, `/timelapse u1 list`. Without one they go to the printer
that's busy, or the USB printer if both or neither are. `/status` lists every
printer, and every push alert is prefixed with the printer's name.

Prometheus: the AI analysis counters include every printer; the
`e3m_printer_*` telemetry gauges stay on the USB printer so existing Grafana
dashboards keep working.

---

## Choosing an AI backend

### Option A — Anthropic (Claude)

Best accuracy. Requires an API key and costs ~$0.40–1.00/hr depending on resolution.

```
ANALYZER_BACKEND=anthropic
ANTHROPIC_API_KEY=sk-ant-...
```

### Option B — Ollama (free, local)

Runs entirely on your machine — no API key, no ongoing cost.

**Install Ollama:**
```bash
# macOS
brew install ollama
brew services start ollama

# or download from https://ollama.com
```

**Pull the recommended model:**
```bash
ollama pull llava:7b    # ~4.1 GB download
```

**Set in `.env`:**
```
ANALYZER_BACKEND=ollama
OLLAMA_MODEL=llava:7b
```

**Model guide for 8 GB RAM (e.g. M2 MacBook Air):**

| Model | Size | Fits in 8 GB? | Quality |
|---|---|---|---|
| `llava:7b` | ~4.1 GB | ✅ Recommended | Good |
| `moondream` | ~1.4 GB | ✅ Easily | Limited |
| `llama3.2-vision:11b` | ~6.2 GB | ⚠️ Will swap | Better |

`llava:7b` is the best balance — fits alongside macOS overhead and uses the M2 GPU via Metal. Consider raising `CONFIDENCE_THRESHOLD` to `0.80` with Ollama, as local models can be overconfident.

---

## Email alerts (optional)

Alerts are sent via SMTP when a failure is detected above the confidence threshold, and again when a print is detected as complete.

### Gmail setup

Gmail requires an App Password when 2FA is enabled:

1. Go to **Google Account → Security → 2-Step Verification → App passwords**
2. Generate a password for "Mail"
3. Use that 16-character password as `SMTP_PASSWORD`
4. Set `SMTP_HOST=smtp.gmail.com` and `SMTP_PORT=587`

---

## Running the app

### Web UI (recommended)

```bash
python web.py
```

Open **http://localhost:8080** in your browser. The dashboard shows:
- Live camera snapshot (refreshes every 10 seconds)
- Confidence gauge with colour coding (green → amber → red)
- Current failure type and AI observation
- Frame and failure counters
- Start / Stop / Compile Timelapse buttons
- Event log of every analysed frame

### CLI

```bash
python monitor.py
```

| Command | Action |
|---|---|
| `start` | Open the camera and begin monitoring |
| `stop` | Stop monitoring |
| `timelapse` | Compile saved frames into an MP4 |
| `status` | Print current status and last result |
| `quit` | Stop and exit |

Live status line while monitoring:
```
  [14:23:01] Status: Monitoring…            | Frames:   12 | Failures:   0 | Confidence: 8.3% | Type: none
             Print progressing normally. First layer adhering well to bed.
```

### Camera selection

If `CAMERA_INDEX=-1` (the default), the app will detect all cameras, save a snapshot thumbnail from each to `/tmp/`, and open them in Preview (macOS) so you can see which index maps to which physical camera. Set `CAMERA_INDEX` in `.env` once confirmed to skip the prompt on future runs.

---

## Run on a Raspberry Pi (recommended for 24/7 use)

A Pi makes the best home for this — always-on, low-power, sitting right next to the printer, with your Mac free. Because the app is a headless web service, moving to a Pi is packaging, not a rewrite. Plug the **printer's USB** and a **USB webcam** into the Pi.

**Requirements:** Raspberry Pi 4 (4 GB+) or Pi 5, Raspberry Pi OS (64-bit), the **Anthropic backend** (local Ollama vision models are too heavy for a Pi).

```bash
git clone https://github.com/btgendler2005/Ender3Monitor.git
cd Ender3Monitor
bash deploy/install_pi.sh        # venv, headless OpenCV, ffmpeg, serial/camera access, systemd service
nano .env                        # set ANTHROPIC_API_KEY, WEB_USERNAME/WEB_PASSWORD, ANALYZER_BACKEND=anthropic
sudo reboot                      # apply the dialout/video group membership
# after reboot it auto-starts; or: sudo systemctl start ender3monitor
```

Then open `http://<pi-ip>:8080`. Logs: `journalctl -u ender3monitor -f`.

**Pi notes**
- The installer adds you to the `dialout` (serial) and `video` (camera) groups — needs a re-login/reboot to take effect.
- The printer enumerates as `/dev/ttyUSB0` or `/dev/ttyACM0`; `PRINTER_PORT=auto` finds it.
- **Spare the SD card:** point timelapse at a USB stick — `TIMELAPSE_DIR=/mnt/usb/timelapse`.
- **Dial the live view down** if CPU is tight (analysis quality is unaffected): `STREAM_FPS=6  STREAM_WIDTH=960  STREAM_HEIGHT=540` in `.env`.
- The service auto-restarts on crash and on boot.

---

## Prometheus & Grafana (optional)

### 1. Install Prometheus

```bash
brew install prometheus
```

Edit `/opt/homebrew/etc/prometheus.yml` and add the scrape job:

```yaml
scrape_configs:
  - job_name: ender3monitor
    static_configs:
      - targets: ['localhost:8000']
```

Start Prometheus:
```bash
brew services start prometheus
# Dashboard at http://localhost:9090
```

#### Thermal-safety alerts (optional, recommended)

`prometheus/thermal_alert.rules.yml` adds fire-safety alerts (nozzle/bed
over-temperature, heater runaway above target, failure to reach temp,
suspect thermistor) — defense-in-depth on top of Marlin's own protection.
Copy it next to `prometheus.yml` and reference it:

```yaml
rule_files:
  - thermal_alert.rules.yml
```

Reload Prometheus; firing alerts show in **Prometheus → Alerts** and
**Grafana → Alerting**. Point Alertmanager or a Grafana contact point at them
for phone/email push.

### 2. Install Grafana

```bash
brew install grafana
brew services start grafana
# Dashboard at http://localhost:3000
# Default login: admin / admin
```

### 3. Connect Grafana to Prometheus

1. Open **http://localhost:3000**
2. Go to **Connections → Data Sources → Add data source**
3. Choose **Prometheus**
4. Set URL to `http://localhost:9090`
5. Click **Save & Test**

### 4. Import the dashboards

1. Go to **Dashboards → Import**
2. Upload from this repo (repeat for each):
   - `grafana/dashboard.json` — **print monitoring** (frames, failures, confidence)
   - `grafana/printer_dashboard.json` — **printer telemetry** (temps, progress, Z, lifetime)
   - `grafana/web_dashboard.json` — **web app / SRE** (HTTP latency, system, internals)
3. Select your Prometheus data source when prompted
4. Click **Import**

### Print-monitoring metrics

| Metric | Type | Description |
|---|---|---|
| `printer_frames_analyzed_total` | Counter | Total frames sent for analysis |
| `printer_failures_detected_total{failure_type}` | Counter | Failures detected, labelled by type |
| `printer_last_confidence_score` | Gauge | Confidence score from the most recent frame |
| `printer_confidence_score_histogram` | Histogram | Distribution of confidence scores |
| `printer_monitoring_active` | Gauge | `1` while monitoring is running, `0` otherwise |

### Printer telemetry metrics

Updated every poll while the printer is connected over USB (NaN when unknown), visualised by `printer_dashboard.json`:

| Metric | Type | Description |
|---|---|---|
| `e3m_printer_nozzle_temp_celsius` / `e3m_printer_nozzle_target_celsius` | Gauge | Nozzle actual / target temp |
| `e3m_printer_bed_temp_celsius` / `e3m_printer_bed_target_celsius` | Gauge | Bed actual / target temp |
| `e3m_printer_z_height_mm` | Gauge | Nozzle Z height. Measured (M114) only while idle; mid-print it is the Z of the current layer from the matched G-code index, and absent when no index matches (M114 would stall motion) |
| `e3m_printer_progress_ratio` | Gauge | Print progress (0..1) |
| `e3m_printer_printing` | Gauge | `1` while a print is active |
| `e3m_printer_elapsed_seconds` / `e3m_printer_remaining_seconds` | Gauge | Elapsed / estimated remaining print time |
| `e3m_printer_lifetime_seconds` | Gauge | Lifetime print time from firmware EEPROM (M78) |
| `e3m_printer_filament_change_pause` | Gauge | `1` while paused for a filament/color change (M600) |
| `e3m_printer_color_changes_total` | Counter | M600 color/filament changes detected mid-print |
| `e3m_printer_filament_present` | Gauge | `1` when the runout sensor reports filament loaded, `0` when it reports none (absent when there is no sensor or polarity isn't calibrated yet) |
| `e3m_printer_filament_runout` | Gauge | `1` while a filament runout is believed to be in progress |
| `e3m_printer_filament_runouts_total` | Counter | Filament runouts detected mid-print |

### Operational / SRE metrics

Served from the same `:8000/metrics` endpoint, visualised by `web_dashboard.json`:

| Metric | Type | Description |
|---|---|---|
| `e3m_http_requests_total{method,path,status}` | Counter | HTTP requests (by route template) |
| `e3m_http_request_duration_seconds` | Histogram | Request latency (p50/p95/p99) |
| `e3m_http_requests_in_progress` | Gauge | In-flight requests |
| `e3m_analysis_duration_seconds{backend}` | Histogram | AI analysis call latency |
| `e3m_analysis_errors_total{backend}` | Counter | AI analysis errors |
| `e3m_camera_frames_total{result}` | Counter | Stream frames captured (ok/fail) |
| `e3m_printer_connected` | Gauge | `1` if the printer is connected over USB |
| `e3m_printer_reconnects_total` / `e3m_printer_serial_errors_total` | Counter | USB reconnects / serial errors |
| `e3m_printer_watchdog_stalls_total` | Counter | Times the watchdog force-closed a port stuck in a blocking read past its timeout |
| `e3m_printer_commands_sent_total{command}` | Counter | G-code commands written to the printer |
| `e3m_printer_commands_per_minute` | Gauge | Commands written in the last 60 s |
| `e3m_printer_ok_wait_seconds{command}` | Histogram | Time from writing a command to its `ok` |
| `e3m_printer_slow_ok_total{command}` | Counter | `ok` replies slower than 1 s (timeouts included) — the stall detector |
| `e3m_printer_ok_timeouts_total{command}` | Counter | Commands that got no `ok` before the timeout |
| `e3m_printer_commands_suppressed_total{command,reason}` | Counter | Commands not sent: `motion_sync` (would drain the motion queue mid-print) or `rate_limit` |
| `e3m_printer_autoreport_active{report}` | Gauge | `1` when the firmware pushes `temp` / `sd` reports itself, `0` when they are polled instead |

The serial metrics are explained in [docs/serial-stalls.md](docs/serial-stalls.md).
| `e3m_ws_clients` | Gauge | Connected dashboard websocket clients |
| `e3m_telegram_commands_total{command}` | Counter | Telegram commands handled |
| `e3m_push_notifications_total{channel,result}` | Counter | Push notifications sent |
| `e3m_system_*` / `e3m_process_*` | Gauge | Host & process CPU / memory / disk (via psutil) |

You can verify the metrics endpoint is working before setting up Prometheus:
```bash
curl http://localhost:8000/metrics
```

---

## Telegram control

Set `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, and `TELEGRAM_ALLOWED_CHATS` (chat IDs allowed to issue commands — your alert channel's ID works) to control the printer from anywhere, with no exposed web server. Commands:

| Command | Action |
|---|---|
| `/status` | Monitoring state, temps, progress, lifetime hours |
| `/ask <question>` | Ask the AI about the live frame (e.g. `/ask is the first layer sticking?`) |
| `/snapshot` | Live camera photo |
| `/pause` `/resume` `/cooldown` | Printer control (USB or network) |
| `/go` `/stop` | Start / stop monitoring |
| `/autostart on\|off` | Toggle auto-start-on-print |
| `/maintenance` | Print hours + upkeep status |
| `/help` | List commands |

On completion the bot also auto-sends a report: stats, final photo, and the timelapse video.

With [network printers](#network-printers-snapmaker-u1--klipper) configured, any command can name a printer first: `/pause u1`, `/snapshot ender`.

---

## Smooth timelapses

By default a frame is saved when the monitor notices the Z height step up.
Mid-print that Z comes from the matched G-code index (the monitor no longer
asks the printer for its position while printing, because that can stall
motion), and without an index it falls back to a frame every 30 seconds. Either
way the head and the bed are somewhere different in every frame and the video
jitters.

For a steady video, let the sliced file say when to take the photo. Each layer
it parks the head at a fixed spot, waits until it has stopped, and announces it
over USB; the monitor takes the frame at that moment. In OrcaSlicer put this in
**Printer settings → Machine G-code → Layer change G-code**:

```gcode
; --- timelapse snapshot ---
G1 E-1 F2400            ; retract so the parked nozzle does not ooze
G1 X5 Y220 F9000        ; park: head to the left, bed pushed forward
M400                    ; wait until the move has really finished
M118 E1 TIMELAPSE_SNAP  ; tell Ender3Monitor to take the photo
G4 P500                 ; hold still for the camera
G1 E1 F2400             ; un-retract
```

Notes:

- The retract lines assume relative extrusion (`M83`), which is OrcaSlicer's
  default. If your profile uses absolute E, remove both `G1 E…` lines.
- Pick a park spot where the head is out of the camera's view of the part, and
  ideally the same spot your end G-code presents the print at, so the final
  frame lines up with the rest.
- It costs roughly 2–3 seconds per layer (travel there and back plus the hold).
- No prime tower is needed.
- Leave **Capture mode** on `auto` or `layer`. The first time the monitor sees
  the marker in a print it logs `Head-parked capture active`, drops the frames
  it had taken before that, and from then on saves only parked frames plus one
  final frame of the finished part. Files without the snippet behave as before.
- The firmware must support `M118` (standard in Marlin 2). If the log line
  never appears, it does not, and capture stays Z-based.

## Project structure

```
Ender3Monitor/
├── ender3monitor/          # Core package
│   ├── __init__.py
│   ├── analyzer.py         # AI analysis — pre-checks + Anthropic/Ollama backends, /ask
│   ├── camera.py           # Camera detection and snapshot capture
│   ├── config.py           # Configuration loaded from .env
│   ├── gcode_index.py      # Slicer-aware status — index sliced G-code, follow it live
│   ├── printer.py          # USB serial G-code control (temps, Z, progress, pause/cooldown)
│   ├── moonraker.py        # Klipper/Moonraker printers over Wi-Fi + built-in camera (Snapmaker U1)
│   ├── push.py             # ntfy / Discord / Telegram notifications + media
│   ├── telegram_bot.py     # Interactive Telegram command bot (/status, /ask, …)
│   ├── maintenance.py      # Print-hours + health tracking (reminders, clog trend)
│   ├── metrics.py          # Prometheus print metrics
│   ├── ops_metrics.py      # Operational/SRE + printer telemetry metrics
│   ├── notifier.py         # SMTP email alerts
│   ├── pricing.py          # Suggested sell-price calc for the completion report
│   ├── settings.py         # Runtime-editable settings (settings.json), validated
│   └── timelapse.py        # Frame saving and MP4 compilation
├── grafana/
│   ├── dashboard.json          # Print-monitoring Grafana dashboard
│   ├── printer_dashboard.json  # Printer telemetry Grafana dashboard
│   └── web_dashboard.json      # Operational / SRE Grafana dashboard
├── prometheus/
│   └── thermal_alert.rules.yml # Thermal-safety alerting rules
├── deploy/
│   ├── ender3monitor.service   # systemd unit template
│   └── install_pi.sh           # Raspberry Pi installer
├── tests/
│   └── test_core.py        # Unit tests — run with: python3 -m pytest tests/
├── .github/workflows/ci.yml    # CI: runs the tests on every push/PR
├── monitor.py              # CLI entry point — run with: python monitor.py
├── web.py                  # Web UI entry point — run with: python web.py
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
├── .gitignore              # Excludes .env, settings.json, timelapse output
├── LICENSE
└── README.md
```

### Running the tests

```bash
pip install pytest
python3 -m pytest tests/ -q
```

Covers the parsing/decision logic: AI response normalization, G-code reply
regexes (M105/M27/M31/M114/M78), frame pre-checks and motion diff, camera-flip
parsing, and maintenance persistence/alerts.

---

## How it works

1. Monitoring starts automatically when the printer begins a print (USB, `AUTO_START_ON_PRINT`), or manually via the UI/CLI/Telegram. During warmup, analysis is gated on real signals — it waits until the print has started and the heaters reach target (a fixed timer is used as a fallback without USB)
2. A background thread wakes up every `CAPTURE_INTERVAL_SECONDS` (default 300s; tighter during the first layer) and captures a single frame, then releases the camera
3. Three fast OpenCV pre-checks run locally (brightness, contrast, edge density) — frames that are too dark, featureless, or not aimed at a printer are rejected without an API call
4. Valid frames are sent to Claude or llava:7b with a structured prompt; the model returns JSON with `failure_detected`, `failure_type`, `confidence`, and `description`
5. If confidence ≥ `CONFIDENCE_THRESHOLD` and a real failure is detected, an email alert is sent with the frame attached
6. Completion is detected from the printer's USB status when connected (monitoring stops the moment the print finishes); otherwise it falls back to camera stillness (4 consecutive still frames). Near the end, failure flagging is suppressed so the parked print head isn't mistaken for a gap/stopped-extrusion failure
7. Every 30 seconds a frame is saved for the timelapse
8. All results are pushed to Prometheus metrics in real time and broadcast to connected web UI clients via WebSocket

---

## License

MIT
