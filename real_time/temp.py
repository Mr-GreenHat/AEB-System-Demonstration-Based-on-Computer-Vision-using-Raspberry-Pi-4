#!/usr/bin/env python3
"""Guarded stationary AEB research demonstrator. Matching AEB_D2_Pedal.ino required.
D2 wheel sensor (48 pulses/rev), A0 calibrated pedal; single T packet carries both.
T rpm speed_mps cumulative_pulses direction pedal_pct pressed adc voltage valid
All distance derived from wheel pulses is equivalent distance, not road travel.
"""

import csv
import datetime
import queue
import cv2
import numpy as np
import time
import math
import threading
import multiprocessing as mp
import os
import signal
import serial
import serial.tools.list_ports
import sys
import argparse, select, termios, tty
from pathlib import Path
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — no Qt/xcb needed
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.ego_sim import EgoVehicle


# Research recorder: independent raw streams, common monotonic clock.
class ResearchRecorder:
    def __init__(self):
        self.start = time.perf_counter()
        self.folder = Path(__file__).resolve().parent / "research_runs" / datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.folder.mkdir(parents=True)
        self.q = queue.SimpleQueue()
        self.error = None
        self.thread = threading.Thread(target=self.worker, daemon=True)
        self.thread.start()
    def log(self, stream, **row):
        self.q.put((stream, {"time_s": time.perf_counter()-self.start, **row}))
    def worker(self):
        files = {}
        try:
            while True:
                item = self.q.get()
                if item is None: break
                name, row = item
                if name not in files:
                    f = (self.folder / (name+".csv")).open("w", newline="")
                    w = csv.DictWriter(f, fieldnames=list(row))
                    w.writeheader()
                    files[name] = f,w
                f,w = files[name]
                w.writerow(row)
                f.flush()
        except Exception as exc:
            self.error = str(exc)
            print("[RESEARCH] Logging failed:", exc, flush=True)
        finally:
            for f,w in files.values(): f.close()
    def close(self):
        self.q.put(None)
        self.thread.join()
        print("[RESEARCH]", self.folder, flush=True)

_rec = None
_trial = 0
_relay_command = None
_warning_command = None
_raw_encoder = None
_raw_ir = None
_arduino_fault = None
_pedal_valid = False
_pedal_trip = False
_pedal_time = 0.0

def record(stream, **row):
    if _rec is not None:
        _rec.log(stream, trial=_trial, **row)

# ============================================================
# RPi GPIO
# ============================================================
try:
    import RPi.GPIO as GPIO
    _ON_RPI = True
except ImportError:
    GPIO = None
    _ON_RPI = False


# ============================================================
# pigpio for stable servo PWM
# ============================================================
try:
    import pigpio as _pigpio_mod
    _pigpio_pi = _pigpio_mod.pi() if _ON_RPI and __name__ == "__main__" else None
    _USE_PIGPIO = _ON_RPI and (_pigpio_pi is not None) and _pigpio_pi.connected
except Exception:
    _pigpio_pi = None
    _USE_PIGPIO = False


# ============================================================
# Arduino serial config
# ============================================================
USE_ARDUINO = True
ARDUINO_PORT = "AUTO"
ARDUINO_BAUD = 115200
ARDUINO_TIMEOUT_SEC = 0.02

# For camera/display debugging only. For real demo, set this False.
ALLOW_RUN_WITHOUT_ARDUINO = False

# If encoder telemetry disappears for too long, force speed to zero.
ARDUINO_TELEMETRY_STALE_SEC = 1.0


# ============================================================
# Timing / display config
# ============================================================
DEBUG_TIMING = True
PRINT_EVERY_N_LOOPS = 150
DISPLAY_EVERY_N = 3
TV_MODE = True
DASHBOARD_MODE = True
SCREEN_W = 1920
SCREEN_H = 1080
TOP_H = int(SCREEN_H * 0.65)
BOTTOM_H = SCREEN_H - TOP_H
CAM_W = int(SCREEN_W * 0.60)
STATUS_W = SCREEN_W - CAM_W
GRAPH_W = int(SCREEN_W * 0.55)
EGO_W = SCREEN_W - GRAPH_W
GRAPH_HISTORY_SEC = 15.0
EXIT_BUTTON_W = 120
EXIT_BUTTON_H = 50
EXIT_BUTTON_MARGIN = 20

CONTROL_HZ = 50
DT = 1.0 / CONTROL_HZ


# ============================================================
# World / display geometry
# ============================================================
WORLD_WIDTH = 1000
WORLD_HEIGHT = 260
ROBOT_Y = WORLD_HEIGHT // 2
OBJECT_Y = WORLD_HEIGHT // 2
BOX_W = 40
BOX_H = 40

MIN_VALID_DISTANCE = 0.10


# ============================================================
# Init behaviour
# ============================================================
INIT_REQUIRED_SAMPLES = 8
INIT_MAX_WAIT_SEC = 2.0


# ============================================================
# TTC / braking thresholds
# ============================================================
SAFE_TTC = 2.6
FCW_TTC = 1.6
PARTIAL_TTC = 0.6

FULL_BRAKE_DECEL = 6.43
PARTIAL_BRAKE_DECEL = FULL_BRAKE_DECEL * 0.4

STOP_EPS = 0.01


# ============================================================
# Demo speed command
# ============================================================
# This is only for requested motor PWM command.
# Actual measured speed comes from Arduino encoder telemetry.
MANUAL_SPEED_STEP = 0.10
MAX_DEMO_SPEED = 5.0
manual_speed_mps = 0.0

MAX_MOTOR_PWM = 255


# ============================================================
# GPIO pin assignments on Raspberry Pi
# ============================================================
# MDD10 PWM/DIR are controlled by Arduino, not Pi.
PIN_SERVO = 18
PIN_BUZZER = 16
BUZZER_TYPE = "active-high"  # steady ON/OFF for the corrected active buzzer wiring
BUZZER_HZ = 2500
_buzzer_pwm = None
PIN_LED = 21
PIN_RELAY = 26       # HIGH = relay coil energised = power CUT, if wired that way

PIN_BTN1 = 5         # speed select
PIN_BTN2 = 6         # IDLE/STOP/CRASH -> INIT
PIN_BTN3 = 25        # RESET -> IDLE

# Optional: if you wired Arduino D7 open-drain pedal output to Pi GPIO.
# Default False because serial telemetry already gives pedal state.
USE_PEDAL_GPIO_FROM_ARDUINO = False
PIN_PEDAL_FROM_ARDUINO = 19   # Arduino D7 open-drain -> Pi GPIO19 with pull-up
PEDAL_GPIO_ACTIVE_LOW = True  # D7 pulls LOW when pedal pressed

BTN_BOUNCE_MS = 200

SPEED_PRESETS_MPS = [2.78, 5.56, 8.33]  # 10, 20, 30 km/h
SPEED_PRESETS_PWM = [51,   96,   140]   # measured open-loop PWM for each speed
_speed_preset_idx = len(SPEED_PRESETS_MPS) - 1

# DS3230 calibrated absolute pulse widths; increasing pulse = deeper brake.
SERVO_AEB_RELEASE_US = 500
SERVO_AEB_PARTIAL_US = 850  # calibrated command requested by operator
SERVO_AEB_FULL_US    = 944
if not 500 <= SERVO_AEB_RELEASE_US < SERVO_AEB_PARTIAL_US < SERVO_AEB_FULL_US <= 2500:
    raise ValueError("Invalid brake servo calibration")

PEDAL_FULL_PERCENT      = 100.0  # pedal % = full servo travel (recalibrated Arduino, pedal now reads 0–100%)

# DS3230 servo (270° version) physical parameters for system latency calculation.
# Full pulse range: 500–2500µs = 270° physical.
# Speed at 5V: 0.20 s/60° → 300 deg/s.
# τ_mechanical = (Δpulse_us / SERVO_PHYS_PULSE_RANGE_US) × SERVO_PHYS_ANGLE_DEG / SERVO_SPEED_DEG_PER_S
SERVO_PHYS_PULSE_RANGE_US = 2000.0   # 2500 - 500 µs spans 270°
SERVO_PHYS_ANGLE_DEG      = 270.0
SERVO_SPEED_DEG_PER_S     = 300.0    # DS3230 at 5V

_latency_log: list = []              # records per AEB trigger for CSV export
_pending_latency_t: float | None = None  # set just before each AEB servo command

_btn_state = [False, False, False]   # True = currently pressed, for edge detection


# ============================================================
# Runtime input state from Arduino
# ============================================================
manual_override = False       # True when analog pedal is pressed
arduino_speed_mps = 0.0
arduino_rpm = 0.0

arduino_pulse_count = 0
arduino_direction = 1
pedal_percent = 0.0
pedal_pressed = False
pedal_adc = 0
pedal_voltage = 0.0
last_telemetry_time = 0.0

# IR-based wheel speed telemetry from the extra optical sensor.
ir_speed_mps = 0.0
ir_rpm = 0.0
ir_pulse_count = 0
last_ir_telemetry_time = 0.0


# ============================================================
# Module-level display state (updated each render loop)
# ============================================================
_exit_requested = False
_ds: dict = {}
_relay_open_after: float | None = None

# ── RPM closed-loop controller (calibrated against test_motor_relay.py) ──
WHEEL_CIRCUMFERENCE_M  = 1.596   # 20-inch wheel: pi × (20 × 0.0254)

_RPM_KP, _RPM_KI, _RPM_KD = 2.0, 0.2, 0.0
SOFT_START_PWM_RATE = 15.0
TAKEOVER_RATIO = 0.80
TAKEOVER_SAMPLES = 3
PWM_RISE_PER_SECOND = 30.0
STARTUP_TIMEOUT = 20.0
SPINUP_LIMIT_S = 45.0
BRAKE_RELEASE_SETTLE_S = 0.5  # provisional, verify mechanically
_RPM_SMOOTH_N = 5
_rpm_buf = []
_enc_rpm_smoothed = 0.0
_rpm_target = 0.0
_rpm_pwm_actual = 0
_rpm_last_enc_t = 0.0
_rpm_prev_enc_t = 0.0
_rpm_phase = "IDLE"
_rpm_output = 0.0
_rpm_i = 0.0
_rpm_p = 0.0
_rpm_ready = 0
_rpm_started = 0.0
_rpm_last_step = 0.0
# Serialize controller updates with start/stop; no queued nonzero commands.
_drive_lock = threading.RLock()
_drive_shutdown = threading.Event()
_drive_fault = None
_main_heartbeat = 0.0
DRIVE_POLL_S = 0.02
MAIN_HEARTBEAT_LIMIT_S = 1.0  # AEB control-loop deadline; not the Arduino watchdog
DISPLAY_INTERVAL_S = 0.33
GUI_POLL_INTERVAL_S = 0.05
GUI_HEARTBEAT_LIMIT_S = 3.0  # display process health, separate from the 1 s control deadline
SHUTDOWN_STOP_TIMEOUT_S = 20.0
COMPACT_W, COMPACT_H = 960, 540


# ============================================================
# Arduino serial driver
# ============================================================
class ArduinoLink:
    def __init__(self, port="AUTO", baud=115200):
        self.port = port
        self.baud = baud
        self.ser = None
        self.connected = False

        self.last_pwm = None
        self.last_dir = None
        self.last_send_time = 0.0

        self.lock = threading.Lock()
        self.running = False
        self.thread = None

    def _auto_find_port(self):
        ports = [p.device for p in serial.tools.list_ports.comports()
                 if p.device.startswith(("/dev/ttyUSB", "/dev/ttyACM"))]
        if len(ports) != 1:
            print("[ARDUINO] Need exactly one USB serial device or explicit ARDUINO_PORT:", ports, flush=True)
            return None
        return ports[0]

    def connect(self):
        port = self.port
        if port == "AUTO":
            port = self._auto_find_port()

        if not port:
            print("[ARDUINO] No serial port found.", flush=True)
            return False

        try:
            self.ser = serial.Serial(
                port=port,
                baudrate=self.baud,
                timeout=0.02,
                write_timeout=0.2,
                exclusive=True,
            )

            # Arduino resets when serial opens.
            time.sleep(2.0)

            self.connected = True
            self.running = True

            print(f"[ARDUINO] Connected on {port} at {self.baud} baud.", flush=True)

            self.thread = threading.Thread(target=self._read_worker, daemon=True)
            self.thread.start()

            self.send_line("STOP")
            self.send_line("PING")
            return True

        except Exception as e:
            self.ser = None
            self.connected = False
            print(f"[ARDUINO] Connect failed on {port}: {e}", flush=True)
            return False

    def send_line(self, line: str):
        if not self.connected or self.ser is None:
            return False

        try:
            with self.lock:
                payload = (line.strip() + "\n").encode("ascii")
                started = time.perf_counter()
                if self.ser.write(payload) != len(payload):
                    raise serial.SerialTimeoutException("Partial serial write")
                record("serial_tx", line=line)
                record("serial_timing", line=line, write_ms=(time.perf_counter()-started)*1000, result="ok")
            return True

        except serial.SerialTimeoutException:
            record("serial_timing", line=line, write_ms=(time.perf_counter()-started)*1000, result="timeout")
            # Write failure: caller must stop the trial; do not blindly retry.
            print(f"[ARDUINO] Serial write timeout (skipping)", flush=True)
            return False
        except Exception as e:
            print(f"[ARDUINO] Serial write failed: {e}", flush=True)
            self.connected = False
            return False

    def set_motor(self, pwm: int, direction: int):
        pwm = int(np.clip(pwm, 0, 255))
        direction = 1 if int(direction) else 0

        # Match the working motor test: one write per fresh telemetry sample.

        ok = self.send_line(f"M {pwm} {direction}")

        if ok:
            self.last_pwm = pwm
            self.last_dir = direction
            self.last_send_time = time.perf_counter()

        return ok

    def stop(self):
        return self.set_motor(0, 1)

    def _read_worker(self):
        pending = bytearray()
        while self.running:
            if not self.connected or self.ser is None:
                time.sleep(0.05)
                continue

            try:
                raw = self.ser.read(min(4096, self.ser.in_waiting or 1))
                if not raw:
                    continue
                pending.extend(raw)
                while b"\n" in pending:
                    packet, _, rest = pending.partition(b"\n")
                    pending = bytearray(rest)
                    line = packet.decode("ascii", errors="replace").strip()
                    if line:
                        self._handle_line(line)
                if len(pending) > 4096:
                    raise RuntimeError("Serial framing error: no newline")

            except Exception as e:
                print(f"[ARDUINO] Read failed: {e}", flush=True)
                self.connected = False
                time.sleep(0.1)

    def _handle_line(self, line: str):
        global arduino_speed_mps, arduino_rpm, arduino_pulse_count
        global arduino_direction, pedal_percent, pedal_pressed, pedal_adc, pedal_voltage
        global manual_override, last_telemetry_time, _rpm_buf, _enc_rpm_smoothed, _rpm_last_enc_t
        global ir_speed_mps, ir_rpm, ir_pulse_count, last_ir_telemetry_time
        global _raw_encoder, _raw_ir, _arduino_fault, _pedal_valid, _pedal_time, _pedal_trip
        record("serial_rx", line=line)
        parts = line.split()
        if not parts: return
        if parts[0] == "PEDAL_TRIP":
            _pedal_trip=True
            return
        if parts[0] == "FAULT":
            _arduino_fault = line
            print("[ARDUINO]", line, flush=True)
            return
        if parts[0] == "READY":
            if _raw_ir is not None: _arduino_fault = "Arduino restarted; restart program"
            print("[ARDUINO]", line, flush=True)
            return
        if parts[0] != "T" or len(parts) != 10: return
        try:
            rpm, speed = float(parts[1]), float(parts[2])
            pulses, direction = int(parts[3]), int(parts[4])
            pct, pressed, adc, voltage, valid = float(parts[5]), int(parts[6]), int(parts[7]), float(parts[8]), int(parts[9])
            if not (all(math.isfinite(v) for v in (rpm,speed,pct,voltage)) and rpm>=0 and speed>=0
                    and 0<=pulses<=0xffffffff and direction==1 and 0<=pct<=100 and pressed in (0,1)
                    and 0<=adc<=1023 and valid in (0,1)):
                raise ValueError("invalid fields")
            if abs(speed-rpm*WHEEL_CIRCUMFERENCE_M/60)>0.02: raise ValueError("speed/RPM mismatch")
            if _raw_ir is not None and pulses < _raw_ir[3]: raise ValueError("counter reset")
        except ValueError as exc:
            _arduino_fault = "Bad telemetry: " + str(exc)
            return
        t = time.perf_counter()
        record("telemetry_timing", gap_ms=(t-last_telemetry_time)*1000 if last_telemetry_time else None, pulses=pulses)
        _pedal_valid, _pedal_time = bool(valid), t
        pedal_percent, pedal_pressed, pedal_adc, pedal_voltage = pct, bool(pressed), adc, voltage
        manual_override = pedal_pressed
        _rpm_buf.append(rpm)
        if len(_rpm_buf)>_RPM_SMOOTH_N: _rpm_buf.pop(0)
        _enc_rpm_smoothed = sum(_rpm_buf)/len(_rpm_buf)
        arduino_rpm = _enc_rpm_smoothed
        arduino_speed_mps = speed
        arduino_pulse_count, arduino_direction = pulses, direction
        ir_rpm, ir_speed_mps, ir_pulse_count = rpm, speed, pulses
        last_telemetry_time = last_ir_telemetry_time = _rpm_last_enc_t = t
        record("ir", rpm=rpm, speed_mps=speed, pulses=pulses, sample_time_s=t-_rec.start if _rec else None)
        if speed*3.6 > MAX_TEST_KMH*1.25:
            print(f"[IR OVERSPEED] raw={rpm:.2f} RPM speed={speed*3.6:.2f} km/h pulses={pulses} PWM={self.last_pwm} relay_cut={_relay_command}", flush=True)
        record("pedal", percent=pct, pressed=pressed, adc=adc, voltage=voltage, valid=valid)
        # Publish one coherent sample last. No second/independent encoder is claimed.
        _raw_ir = (t, rpm, speed, pulses, pct, bool(pressed), bool(valid), _enc_rpm_smoothed)

    def close(self):
        self.running = False
        try:
            self.stop()
            time.sleep(0.05)
        except Exception:
            pass

        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:
                pass

        self.connected = False
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(timeout=0.5)


_arduino = ArduinoLink(ARDUINO_PORT, ARDUINO_BAUD)


# ============================================================
# Drive motor functions — RPM closed-loop
# ============================================================
def set_drive_speed_mps(speed_mps: float):
    with _drive_lock:
        if _drive_fault or _drive_shutdown.is_set():
            raise RuntimeError(_drive_fault or "Controller shutting down")
        _set_drive_speed_locked(speed_mps)


def _set_drive_speed_locked(speed_mps: float):
    global _rpm_target, _rpm_phase, _rpm_output, _rpm_pwm_actual, _rpm_i, _rpm_p
    global _rpm_ready, _rpm_started, _rpm_last_step, _rpm_prev_enc_t
    if manual_override or not telemetry_ok() or speed_mps <= 0:
        stop_drive_motor(); raise RuntimeError("Cannot initiate drive: invalid telemetry or pedal")
    target = speed_mps*60/WHEEL_CIRCUMFERENCE_M
    if abs(target-_rpm_target)<0.01: return
    # Explicit zero/STOP before energizing relay, as in the standalone test.
    if not _arduino.send_line("STOP") or not _arduino.set_motor(0, 1):
        raise RuntimeError("Startup zero command failed")
    if not telemetry_ok() or manual_override or _pedal_trip:
        raise RuntimeError("Drive permission changed during startup")
    _rpm_target=target; _rpm_phase="SOFT_START"; _rpm_output=0.; _rpm_pwm_actual=0
    _rpm_i=_rpm_p=0.; _rpm_ready=0
    _rpm_started=_rpm_last_step=time.perf_counter(); _rpm_prev_enc_t=_rpm_last_enc_t


def stop_drive_motor():
    with _drive_lock:
        _stop_drive_locked()


def _stop_drive_locked():
    global _rpm_target, _rpm_pwm_actual, _rpm_phase, _rpm_output, _rpm_i, _rpm_p
    _rpm_target=0.; _rpm_pwm_actual=0; _rpm_phase="IDLE"; _rpm_output=_rpm_i=_rpm_p=0.
    if USE_ARDUINO and _arduino.connected:
        # STOP is not rate limited. Firmware maintains its pedal latch until reset.
        if _arduino.send_line("STOP"):
            _arduino.last_pwm=0; _arduino.last_send_time=time.perf_counter()


def tick_rpm_controller():
    global _rpm_pwm_actual, _rpm_prev_enc_t, _rpm_phase, _rpm_output, _rpm_i, _rpm_p, _rpm_ready, _rpm_last_step
    if _rpm_target<=0: return
    sample=_raw_ir
    issue = telemetry_problem(sample)
    if issue: raise RuntimeError(issue)
    if manual_override or sample[5] or _pedal_trip:
        set_relay_output(True)
        _stop_drive_locked()
        return  # main state machine handles manual braking
    now=time.perf_counter()
    if now-_rpm_started<BRAKE_RELEASE_SETTLE_S: return
    if _relay_command is not False: return
    if sample[0]<=_rpm_prev_enc_t: return  # no nonzero keepalive without fresh data
    _rpm_prev_enc_t=sample[0]
    dt=max(0.,min(.1,sample[0]-_arduino.last_send_time)); _rpm_last_step=now
    rpm=sample[7]; error=_rpm_target-rpm
    # Restore original two-phase PI calculation, without integral resets.
    # Keep the original standalone overspeed guard as well as the absolute guard.
    if _rpm_phase=="SOFT_START":
        if now-_rpm_started>=STARTUP_TIMEOUT: raise RuntimeError("Soft start timeout")
        _rpm_ready=_rpm_ready+1 if rpm>=TAKEOVER_RATIO*_rpm_target else 0
        if _rpm_ready>=TAKEOVER_SAMPLES:
            _rpm_output=float(_rpm_pwm_actual); _rpm_p=_RPM_KP*error; _rpm_i=_rpm_output-_rpm_p
            _rpm_phase="PI"
            record("controller_event", event="PI_TAKEOVER", elapsed_s=now-_rpm_started, rpm=rpm, pwm=_rpm_pwm_actual)
        elif _rpm_ready==0:
            _rpm_output=min(MAX_MOTOR_PWM,_rpm_output+SOFT_START_PWM_RATE*dt)
    else:
        upper=min(MAX_MOTOR_PWM,_rpm_output+PWM_RISE_PER_SECOND*dt)
        _rpm_p=_RPM_KP*error
        candidate=max(-MAX_MOTOR_PWM,min(MAX_MOTOR_PWM,_rpm_i+_RPM_KI*error*.1))
        trial=_rpm_p+candidate
        if 0<=trial<=upper or (trial>upper and error<0) or (trial<0 and error>0): _rpm_i=candidate
        _rpm_output=max(0.,min(upper,_rpm_p+_rpm_i))
    _rpm_pwm_actual=int(_rpm_output)
    # Recheck after calculation; never send nonzero PWM after a known stop/fault.
    if _drive_shutdown.is_set() or time.perf_counter()-_main_heartbeat > MAIN_HEARTBEAT_LIMIT_S:
        raise RuntimeError(f"Main control loop stalled: {(time.perf_counter()-_main_heartbeat)*1000:.1f} ms (limit {MAIN_HEARTBEAT_LIMIT_S*1000:.0f} ms)")
    if _relay_command is not False:
        return
    if telemetry_problem() or manual_override or _pedal_trip:
        set_relay_output(True)
        _stop_drive_locked()
        raise RuntimeError("Drive permission changed before motor write")
    if not _arduino.set_motor(_rpm_pwm_actual,1): raise RuntimeError("Motor command failed")
    record("startup_trace", phase=_rpm_phase, elapsed_s=now-_rpm_started, pwm=_rpm_pwm_actual, pulses=sample[3], raw_rpm=sample[1], filtered_rpm=rpm, pedal_pct=sample[4], relay_cut_command=_relay_command)
    record("motor_control", phase=_rpm_phase, target_rpm=_rpm_target, rpm=rpm, error_rpm=error, pwm=_rpm_pwm_actual, p=_rpm_p, i=_rpm_i, d=0.)


def drive_worker():
    global _drive_fault
    while not _drive_shutdown.is_set():
        with _drive_lock:
            if _rpm_target > 0 and not _drive_shutdown.is_set():
                try:
                    if time.perf_counter()-_main_heartbeat > MAIN_HEARTBEAT_LIMIT_S:
                        raise RuntimeError(f"Main control loop stalled: {(time.perf_counter()-_main_heartbeat)*1000:.1f} ms (limit {MAIN_HEARTBEAT_LIMIT_S*1000:.0f} ms)")
                    tick_rpm_controller()
                except Exception as exc:
                    _drive_fault = str(exc)
                    try:
                        set_relay_output(True)
                    finally:
                        _stop_drive_locked()
                    print("[DRIVE]", _drive_fault, flush=True)
        _drive_shutdown.wait(DRIVE_POLL_S)


# ============================================================
# GPIO callbacks
# ============================================================
def _pedal_gpio_callback(channel):
    global manual_override, pedal_pressed

    if not USE_PEDAL_GPIO_FROM_ARDUINO:
        return

    raw = GPIO.input(PIN_PEDAL_FROM_ARDUINO)

    if PEDAL_GPIO_ACTIVE_LOW:
        pressed = raw == GPIO.LOW
    else:
        pressed = raw == GPIO.HIGH

    pedal_pressed = pressed
    manual_override = pressed

    if pressed:
        stop_drive_motor()
        print("[PEDAL GPIO] Manual override active", flush=True)
    else:
        print("[PEDAL GPIO] Manual override released", flush=True)


# ============================================================
# GPIO setup / teardown
# ============================================================
_servo_pwm = None
_last_servo_pulse_us = None


def _safe_add_event(pin, edge, callback, bouncetime=0):
    try:
        GPIO.remove_event_detect(pin)
    except Exception:
        pass

    try:
        if bouncetime:
            GPIO.add_event_detect(pin, edge, callback=callback, bouncetime=bouncetime)
        else:
            GPIO.add_event_detect(pin, edge, callback=callback)

    except RuntimeError as e:
        print(
            f"[GPIO] Warning: edge detection on pin {pin} failed ({e})",
            flush=True,
        )


def setup_gpio():
    global _servo_pwm, _last_servo_pulse_us, _buzzer_pwm

    if not _ON_RPI:
        print("[GPIO] Not running on Raspberry Pi. GPIO disabled.", flush=True)
        return

    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BCM)

    GPIO.setup(PIN_RELAY, GPIO.OUT, initial=GPIO.HIGH)
    GPIO.setup(PIN_LED, GPIO.OUT, initial=GPIO.LOW)
    GPIO.setup(PIN_BUZZER, GPIO.OUT, initial=GPIO.HIGH if BUZZER_TYPE == "active-low" else GPIO.LOW)
    if BUZZER_TYPE == "passive":
        _buzzer_pwm = GPIO.PWM(PIN_BUZZER, BUZZER_HZ)
        _buzzer_pwm.start(0)
    print(f"[GPIO] Buzzer BCM {PIN_BUZZER}: {BUZZER_TYPE}", flush=True)

    for pin in (PIN_BTN1, PIN_BTN2, PIN_BTN3):
        GPIO.setup(pin, GPIO.IN, pull_up_down=GPIO.PUD_UP)

    if USE_PEDAL_GPIO_FROM_ARDUINO:
        # Arduino D7 open-drain pedal output should connect here.
        # Pi uses pull-up to 3.3 V.
        pull = GPIO.PUD_UP if PEDAL_GPIO_ACTIVE_LOW else GPIO.PUD_DOWN
        GPIO.setup(PIN_PEDAL_FROM_ARDUINO, GPIO.IN, pull_up_down=pull)
        _safe_add_event(
            PIN_PEDAL_FROM_ARDUINO,
            GPIO.BOTH,
            _pedal_gpio_callback,
            bouncetime=50,
        )

    _release_pulse_us = SERVO_AEB_RELEASE_US
    _last_servo_pulse_us = _release_pulse_us
    if _USE_PIGPIO:
        result = _pigpio_pi.set_servo_pulsewidth(PIN_SERVO, _release_pulse_us)
        if result != 0: raise RuntimeError(f"Servo release command failed: {result}")
        print("[GPIO] Servo on pigpio hardware timing.", flush=True)
    else:
        GPIO.setup(PIN_SERVO, GPIO.OUT)
        _servo_pwm = GPIO.PWM(PIN_SERVO, 50)
        _servo_pwm.start(_release_pulse_us / 20000.0 * 100.0)
        print("[GPIO] Servo on RPi.GPIO software PWM.", flush=True)


def cleanup_gpio():
    if _ON_RPI:
        try:
            set_warning_output(False)
            set_relay_output(True)
            set_servo_us(SERVO_AEB_RELEASE_US)
            time.sleep(0.3)
        except Exception:
            pass

        try:
            if _USE_PIGPIO:
                _pigpio_pi.set_servo_pulsewidth(PIN_SERVO, 0)
                _pigpio_pi.stop()
            elif _servo_pwm:
                _servo_pwm.stop()
        except Exception:
            pass

        try:
            GPIO.cleanup()
        except Exception:
            pass

    _arduino.close()


# ============================================================
# Actuator outputs
# ============================================================
def set_relay_output(energize: bool):
    """
    energize=True  -> relay coil ON  -> power CUT
    energize=False -> relay coil OFF -> normal power ON

    WARNING:
    Only use this to cut the drive motor or unsafe actuator power.
    Do NOT cut servo-brake power during AEB braking if the servo needs power to hold brake.
    """
    if not _ON_RPI:
        return

    GPIO.output(PIN_RELAY, GPIO.HIGH if energize else GPIO.LOW)
    global _relay_command
    if _relay_command != energize:
        _relay_command = energize
        record("relay", cut_command=energize)


def schedule_relay_cut(delay_s: float = 0.075):
    """
    Normal-stop sequence: stop motor first, then open relay after delay_s.
    Lets actively driven current decay before breaking the circuit.
    Emergency: call set_relay_output(True) directly — don't use this.
    """
    global _relay_open_after
    _relay_open_after = time.perf_counter() + delay_s


def cancel_relay_cut():
    global _relay_open_after
    _relay_open_after = None


def set_warning_output(enabled: bool):
    if not _ON_RPI:
        return

    global _warning_command
    if _warning_command == enabled:
        return
    state = GPIO.HIGH if enabled else GPIO.LOW
    GPIO.output(PIN_LED, state)
    if BUZZER_TYPE == "passive":
        if _buzzer_pwm is not None:
            _buzzer_pwm.ChangeDutyCycle(50 if enabled else 0)
    elif BUZZER_TYPE == "active-low":
        GPIO.output(PIN_BUZZER, GPIO.LOW if enabled else GPIO.HIGH)
    else:
        GPIO.output(PIN_BUZZER, state)
    if _warning_command != enabled:
        _warning_command = enabled
        record("warning", enabled=enabled)


def set_brake_output(level: float):
    """
    Servo brake only.
    This does NOT control the MDD10 drive motor.
    """
    level = float(np.clip(level, 0.0, 1.0))
    set_servo_us(SERVO_AEB_RELEASE_US + level * (SERVO_AEB_FULL_US - SERVO_AEB_RELEASE_US))


def set_servo_us(us: float):
    global _last_servo_pulse_us, _pending_latency_t, _latency_log
    pulse_us = round(float(np.clip(us, SERVO_AEB_RELEASE_US, SERVO_AEB_FULL_US)))

    prev_pulse = _last_servo_pulse_us
    if pulse_us == prev_pulse:
        _pending_latency_t = None
        return
    if not _ON_RPI:
        _pending_latency_t = None
        return

    if _USE_PIGPIO and _pigpio_pi is not None:
        result = _pigpio_pi.set_servo_pulsewidth(PIN_SERVO, pulse_us)
        if result != 0: raise RuntimeError(f"Servo command failed: {result}")
    elif _servo_pwm is not None:
        _servo_pwm.ChangeDutyCycle(pulse_us / 20000.0 * 100.0)

    else:
        raise RuntimeError("No servo PWM backend")
    _last_servo_pulse_us = pulse_us
    record("servo", pulse_us=pulse_us, previous_pulse_us=prev_pulse, aeb_trigger_clock=_pending_latency_t, command_clock_s=time.perf_counter()-_rec.start if _rec else None)
    if _pending_latency_t is not None and prev_pulse is not None:
        t_cmd = time.perf_counter()
        tau_elec = t_cmd - _pending_latency_t
        delta_pulse = abs(pulse_us - prev_pulse)
        phys_deg = delta_pulse / SERVO_PHYS_PULSE_RANGE_US * SERVO_PHYS_ANGLE_DEG
        tau_mech = phys_deg / SERVO_SPEED_DEG_PER_S
        tau_sys  = tau_elec + tau_mech
        latency_row = {
            "t_trigger": _pending_latency_t,
            "tau_electronic_ms": round(tau_elec * 1000, 3),
            "tau_mechanical_ms": round(tau_mech * 1000, 3),
            "tau_system_ms":     round(tau_sys  * 1000, 3),
            "delta_pulse_us":    delta_pulse,
            "phys_deg":          round(phys_deg, 2),
        }
        _latency_log.append(latency_row)
        record("latency_estimate", **latency_row)
        print(
            f"[LATENCY] τ_elec={tau_elec*1000:.2f}ms  "
            f"τ_mech={tau_mech*1000:.1f}ms  "
            f"τ_sys={tau_sys*1000:.1f}ms  "
            f"(Δ{delta_pulse}µs = {phys_deg:.1f}° physical)",
            flush=True,
        )
        _pending_latency_t = None


MANUAL_PEDAL_START_PCT = 50.0

def manual_pedal_servo_us(percent: float) -> float:
    ratio = max(0.0, min(1.0, (percent - MANUAL_PEDAL_START_PCT) / (100.0 - MANUAL_PEDAL_START_PCT)))
    return SERVO_AEB_RELEASE_US + ratio * (SERVO_AEB_FULL_US - SERVO_AEB_RELEASE_US)



# ============================================================
# Vision thread
# ============================================================
class _VisionState:
    def __init__(self):
        self.lock = threading.Lock()
        self.distance = None
        self.frame = None
        self.running = True
        self.updated = 0.0


_vis = _VisionState()


def _vision_worker(sample_queue=None):
    from analysis.webcam_distance_test import main as vision_main
    frame_count = 0
    t_start = time.perf_counter()

    for frame, tracks in vision_main(yield_every_frame=True):
        if not _vis.running:
            break

        frame_count += 1
        elapsed = time.perf_counter() - t_start
        if elapsed >= 5.0:
            print(
                f"[YOLO] {frame_count / elapsed:.1f} FPS "
                f"({1000 * elapsed / frame_count:.1f} ms/frame)",
                flush=True,
            )
            frame_count = 0
            t_start = time.perf_counter()

        dist = _get_closest_live_distance(tracks)
        if not _vis.running:
            break
        stamp = time.perf_counter()
        if sample_queue is None:
            record("vision", distance_m=dist, track_count=len(tracks))
        else:
            try:
                sample_queue.put_nowait((stamp, dist, len(tracks)))
            except queue.Full:
                pass  # display-only data must never block a control process
        with _vis.lock:
            _vis.distance = dist
            _vis.frame = frame
            _vis.updated = stamp


# ============================================================
# Helpers
# ============================================================
def depth_to_meters(depth_value: float) -> float:
    return max(float(depth_value), 0.0)


def _get_closest_live_distance(tracks) -> float | None:
    closest = None

    for _, tr in tracks.items():
        depth = getattr(tr, "smoothed_depth", None)
        if depth is None:
            continue

        try:
            depth = float(depth)
        except (TypeError, ValueError):
            continue

        if not np.isfinite(depth):
            continue

        d_m = depth_to_meters(depth)
        if d_m < MIN_VALID_DISTANCE:
            continue

        if closest is None or d_m < closest:
            closest = d_m

    return closest


def ttc_from(distance_m: float, speed_mps: float) -> float:
    if speed_mps <= 1e-6:
        return math.inf
    return distance_m / speed_mps


def stopping_distance(speed_mps: float, decel_mps2: float) -> float:
    if speed_mps <= 1e-6 or decel_mps2 <= 1e-6:
        return 0.0
    return (speed_mps ** 2) / (2.0 * decel_mps2)


def ttc_status(ttc: float) -> str:
    if not math.isfinite(ttc) or ttc > SAFE_TTC:
        return "SAFE"
    if ttc > FCW_TTC:
        return "FCW"
    if ttc > PARTIAL_TTC:
        return "PARTIAL"
    return "EMERGENCY"


def reset_ego(ego: EgoVehicle):
    if hasattr(ego, "reset") and callable(getattr(ego, "reset")):
        ego.reset()
    else:
        for attr in ("position", "z", "velocity"):
            if hasattr(ego, attr):
                setattr(ego, attr, 0.0)
    ego.set_speed(0.0)


def first_state_idx(state_log, target):
    for i, s in enumerate(state_log):
        if s == target:
            return i
    return None


# ============================================================
# Dashboard display helpers
# ============================================================
def _resize_letterbox(img, target_w, target_h):
    h, w = img.shape[:2]
    scale = min(target_w / w, target_h / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (nw, nh))
    out = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    pad_x = (target_w - nw) // 2
    pad_y = (target_h - nh) // 2
    out[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    return out


def _status_color(state_str):
    return {
        "IDLE":      (160, 160, 160),
        "INIT":      (200, 200,   0),
        "RUN":       (  0, 220,   0),
        "FCW":       (  0, 200, 255),
        "PARTIAL":   (  0, 165, 255),
        "EMERGENCY": (  0,   0, 255),
        "STOP":      (  0, 255, 255),
        "MANUAL":    (  0, 165, 255),
        "PEDAL_RUN": (  0, 220, 0),
        "CRASH":     (  0,   0, 255),
    }.get(state_str, (200, 200, 200))


def _draw_label_value(img, y, label, value,
                      lcolor=(180, 180, 180), vcolor=(255, 255, 255), scale=0.75):
    cv2.putText(img, label, (20, y),
                cv2.FONT_HERSHEY_SIMPLEX, scale, lcolor, 1, cv2.LINE_AA)
    cv2.putText(img, str(value), (230, y),
                cv2.FONT_HERSHEY_SIMPLEX, scale, vcolor, 2, cv2.LINE_AA)


def _draw_status_panel(panel):
    state_str   = _ds.get("state", "IDLE")
    curr_speed  = _ds.get("current_speed", 0.0)
    vdist       = _ds.get("virtual_distance", None)
    _ttc        = _ds.get("ttc", math.inf)
    _brake_on   = _ds.get("brake_on", False)
    _warning_on = _ds.get("warning_on", False)
    _brake_lvl  = _ds.get("brake_level", 0.0)
    _manual_ov  = _ds.get("manual_override", False)
    _tgt_speed  = _ds.get("manual_speed_mps", 0.0)
    _pedal_pct  = _ds.get("pedal_percent", 0.0)

    h, w = panel.shape[:2]
    col = _status_color(state_str)

    cv2.rectangle(panel, (0, 0), (w, 60), (30, 30, 30), -1)
    cv2.putText(panel, _ds.get("heading", "AEB DEMO DASHBOARD"), (20, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.rectangle(panel, (0, 70), (w, 155), col, -1)
    cv2.putText(panel, state_str, (20, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 2.4, (0, 0, 0), 5, cv2.LINE_AA)

    ttc_str  = f"{_ttc:.2f} s" if math.isfinite(_ttc) else "---"
    dist_str = f"{vdist:.2f} m" if vdist is not None else "---"
    spd_str  = f"{curr_speed:.2f} m/s  ({curr_speed * 3.6:.1f} km/h)"
    tgt_str  = f"{_tgt_speed:.2f} m/s  ({_tgt_speed * 3.6:.1f} km/h)"

    y, dy = 200, 52
    for lbl, val, vc in [
        ("Speed:",    spd_str,                        col),
        ("Target:",   tgt_str,                        (200, 200, 200)),
        ("Distance:", dist_str,                       (255, 255, 255)),
        ("TTC:",      ttc_str,                        (0, 255, 255) if math.isfinite(_ttc) else (160, 160, 160)),
        ("Brake:",    "ON" if _brake_on else "off",   (0, 0, 255) if _brake_on else (160, 160, 160)),
        ("Warning:",  "ON" if _warning_on else "off", (0, 200, 255) if _warning_on else (160, 160, 160)),
        ("Override:", "YES" if _manual_ov else "no",  (0, 0, 255) if _manual_ov else (160, 160, 160)),
        ("Pedal:",    f"{_pedal_pct:.1f}%",           (200, 200, 200)),
    ]:
        _draw_label_value(panel, y, lbl, val, vcolor=vc)
        y += dy

    bar_y = h - 80
    bar_w = int((w - 40) * _brake_lvl)
    cv2.rectangle(panel, (20, bar_y), (w - 20, bar_y + 30), (50, 50, 50), -1)
    if bar_w > 0:
        bar_col = (0, 0, 255) if _brake_lvl > 0.6 else (0, 165, 255)
        cv2.rectangle(panel, (20, bar_y), (20 + bar_w, bar_y + 30), bar_col, -1)
    cv2.putText(panel, f"Brake: {int(_brake_lvl * 100)}%",
                (20, bar_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1, cv2.LINE_AA)


def _draw_live_graph(panel):
    _time_log  = _ds.get("time_log", [])
    _speed_log = _ds.get("speed_log", [])

    h, w = panel.shape[:2]
    cv2.rectangle(panel, (0, 0), (w, h), (15, 15, 15), -1)
    cv2.putText(panel, "Speed vs Time", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 220, 220), 2, cv2.LINE_AA)

    if len(_time_log) < 2:
        cv2.putText(panel, "Waiting for data...", (20, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 120, 120), 1, cv2.LINE_AA)
        return

    t_now = _time_log[-1]
    t_min = max(t_now - GRAPH_HISTORY_SEC, _time_log[0])
    t_max = t_now

    idx_start = 0
    for i, t in enumerate(_time_log):
        if t >= t_min:
            idx_start = i
            break

    t_win = _time_log[idx_start:]
    s_win = _speed_log[idx_start:]
    if not t_win:
        return

    s_max = max(max(s_win), 1.0)
    ml, mr, mt, mb = 60, 20, 50, 40
    pw = w - ml - mr
    ph = h - mt - mb

    def px(t_val):
        return ml + int((t_val - t_min) / max(t_max - t_min, 1e-6) * pw)

    def py(s_val):
        return mt + ph - int(s_val / s_max * ph)

    for i in range(5):
        cv2.line(panel, (ml + int(i / 4 * pw), mt), (ml + int(i / 4 * pw), mt + ph), (40, 40, 40), 1)
    for i in range(5):
        cv2.line(panel, (ml, mt + int(i / 4 * ph)), (ml + pw, mt + int(i / 4 * ph)), (40, 40, 40), 1)

    cv2.line(panel, (ml, mt), (ml, mt + ph), (100, 100, 100), 2)
    cv2.line(panel, (ml, mt + ph), (ml + pw, mt + ph), (100, 100, 100), 2)

    pts = [(px(t), py(s)) for t, s in zip(t_win, s_win)]
    for i in range(1, len(pts)):
        cv2.line(panel, pts[i - 1], pts[i], (0, 220, 80), 2, cv2.LINE_AA)

    cv2.putText(panel, f"{s_max:.1f}", (5, mt + 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)
    cv2.putText(panel, "0.0", (5, mt + ph),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)


def _draw_ego_animation(panel):
    _state   = _ds.get("state", "IDLE")
    _lock_d  = _ds.get("locked_initial_distance", None)
    _robot_z = _ds.get("robot_z", 0.0)

    h, w = panel.shape[:2]
    cv2.rectangle(panel, (0, 0), (w, h), (10, 10, 30), -1)

    road_y1 = int(h * 0.38)
    road_y2 = int(h * 0.62)
    cv2.rectangle(panel, (0, road_y1), (w, road_y2), (50, 50, 50), -1)
    cy = (road_y1 + road_y2) // 2

    for i in range(0, w, 60):
        cv2.rectangle(panel, (i, cy - 3), (i + 30, cy + 3), (180, 180, 0), -1)

    span_m = max(_lock_d if _lock_d else 5.0, 5.0)
    margin = 80
    road_w = w - 2 * margin

    rx = margin + int((_robot_z / span_m) * road_w)
    rx = min(max(rx, margin), w - margin - BOX_W)

    obj_x = margin + road_w
    if _lock_d is not None:
        obj_x = margin + int((_lock_d / span_m) * road_w)
        obj_x = min(max(obj_x, margin), w - margin - BOX_W)

    robot_col = (0, 200, 0) if _state != "CRASH" else (0, 0, 255)
    cv2.rectangle(panel, (rx, road_y1 + 5), (rx + BOX_W, road_y2 - 5), robot_col, -1)
    cv2.putText(panel, "EGO", (rx + 4, cy + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)

    if _lock_d is not None:
        cv2.rectangle(panel, (obj_x, road_y1 + 5), (obj_x + BOX_W, road_y2 - 5), (0, 0, 200), -1)
        cv2.putText(panel, "OBJ", (obj_x + 4, cy + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        gap_col = (
            (0, 255, 0) if _state in ("RUN", "IDLE", "INIT")
            else (0, 165, 255) if _state == "FCW"
            else (0, 0, 255)
        )
        cv2.line(panel, (rx + BOX_W, cy), (obj_x, cy), gap_col, 3, cv2.LINE_AA)

    col = _status_color(_state)
    cv2.putText(panel, _state, (20, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, col, 3, cv2.LINE_AA)


def _exit_button_rect():
    if DASHBOARD_MODE:
        return 865, 500, 950, 532
    x1 = SCREEN_W - EXIT_BUTTON_W - EXIT_BUTTON_MARGIN
    y1 = EXIT_BUTTON_MARGIN
    x2 = SCREEN_W - EXIT_BUTTON_MARGIN
    y2 = EXIT_BUTTON_MARGIN + EXIT_BUTTON_H
    return x1, y1, x2, y2


def _draw_exit_button(img):
    x1, y1, x2, y2 = _exit_button_rect()
    cv2.rectangle(img, (x1, y1), (x2, y2), (60, 60, 60), -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), (180, 180, 180), 2)
    cv2.putText(img, "EXIT", (x1 + 20, y2 - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)


def _mouse_callback(event, x, y, flags, param):
    global _exit_requested
    if event == cv2.EVENT_LBUTTONDOWN:
        x1, y1, x2, y2 = _exit_button_rect()
        if x1 <= x <= x2 and y1 <= y <= y2:
            _exit_requested = True


def _make_dashboard(cam_frame):
    # Low-cost dashboard: fixed-size canvas and bounded graph history.
    dash = np.zeros((COMPACT_H, COMPACT_W, 3), dtype=np.uint8)
    dash[:310,:550] = _resize_letterbox(cam_frame,550,310)
    state = _ds.get("state", "IDLE")
    color = _status_color(state)
    def label(x,y,value,scale=.53,col=(225,225,225)):
        cv2.putText(dash,str(value),(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,col,1,cv2.LINE_AA)
    label(565,25,state,.8,color)
    label(565,51,_ds.get("heading", "")[:49],.37)
    speed = _ds.get("current_speed",0)*3.6
    target = _ds.get("manual_speed_mps",0)*3.6
    gap = _ds.get("virtual_distance")
    ttc = _ds.get("ttc",math.inf)
    label(565,85,f"Speed: {speed:.2f} km/h | Target: {target:.0f}")
    label(565,113,"Virtual gap: " + (f"{gap:.2f} m" if gap is not None else "---"))
    if _ds.get("manual_distance"):
        camera = _ds.get("display_camera_distance")
        label(565,280,"Camera (display only): " + (f"{camera:.2f} m" if camera is not None else "---"),.43)
        initial_value = _ds.get("locked_initial_distance")
        label(565,302,"Manual initial: " + (f"{initial_value:.2f} m" if initial_value is not None else "---"),.43)
    label(565,141,"TTC: " + (f"{ttc:.2f} s" if math.isfinite(ttc) else "---"))
    label(565,169,f"Pedal: {_ds.get('pedal_percent',0):.1f}%")
    label(565,197,"Warning: " + ("ON" if _ds.get("warning_on") else "OFF"))
    brake=max(0,min(1,_ds.get("brake_level",0)))
    label(565,225,f"Brake command: {brake*100:.0f}%")
    cv2.rectangle(dash,(565,240),(930,257),(75,75,75),-1)
    if brake: cv2.rectangle(dash,(565,240),(565+int(365*brake),257),(0,165,255),-1)
    label(12,335,"Wheel speed (km/h) — last 15 s")
    ts=np.asarray(_ds.get("time_log",[]),dtype=float)
    vs=np.asarray(_ds.get("speed_log",[]),dtype=float)*3.6
    if len(ts)>1:
        mask=ts>=ts[-1]-15
        ts,vs=ts[mask],vs[mask]
        step=max(1,int(math.ceil(len(ts)/100)))
        ts,vs=ts[::step],vs[::step]
        top=max(1.,float(np.max(vs)),target)
        xs=40+np.clip((ts-ts[0])/max(15.,ts[-1]-ts[0]),0,1)*500
        ys=510-np.clip(vs/top,0,1)*150
        pts=np.column_stack((xs,ys)).astype(np.int32)
        cv2.polylines(dash,[pts],False,(0,220,80),2)
        label(8,365,f"{top:.0f}",.4)
    cv2.line(dash,(40,360),(40,510),(100,100,100),1)
    cv2.line(dash,(40,510),(540,510),(100,100,100),1)
    label(565,335,"Virtual approach")
    cv2.line(dash,(580,410),(930,410),(100,100,100),2)
    initial=_ds.get("locked_initial_distance")
    z=_ds.get("robot_z",0.)
    fraction=max(0,min(1,z/initial)) if initial and initial>0 else 0
    x=580+int(310*fraction)
    cv2.rectangle(dash,(x,380),(x+30,410),(0,200,0),-1)
    if initial is not None: cv2.rectangle(dash,(915,380),(945,410),(0,0,200),-1)
    label(565,463,"v speed | m mode | b brake",.48)
    label(565,485,"i start | r reset | SPACE stop | q exit",.43)
    cv2.rectangle(dash,(865,500),(950,532),(50,50,150),-1)
    label(880,522,"EXIT",.55)
    return dash


def _show(cam_frame, world_img):
    if DASHBOARD_MODE:
        dash = _make_dashboard(cam_frame)
        cv2.imshow("AEB System", dash)
    elif TV_MODE:
        cam_h, cam_w = cam_frame.shape[:2]
        w_h = cam_w * WORLD_HEIGHT // WORLD_WIDTH
        world_scaled = cv2.resize(world_img, (cam_w, w_h))
        combined = np.vstack([cam_frame, world_scaled])
        cv2.imshow("AEB System", combined)
    else:
        cv2.imshow("CV + Tracking", cam_frame)
        cv2.imshow("2D World", world_img)


def _gui_process(snapshots, keys, vision_samples, beats, stop, use_vision):
    """Display/YOLO only. No GPIO, serial, relay, or motor/servo commands."""
    global _exit_requested
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        os.nice(5)  # give the independent control process scheduling preference
    except OSError:
        pass
    cv2.setNumThreads(1)
    vision = None
    try:
        cv2.namedWindow("AEB System", cv2.WINDOW_NORMAL)
        cv2.setWindowProperty("AEB System", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.setMouseCallback("AEB System", _mouse_callback)
        if use_vision:
            vision = threading.Thread(target=_vision_worker, args=(vision_samples,), daemon=True)
            vision.start()
        last_render = 0.
        rendered = False
        while not stop.is_set() and not _exit_requested:
            while True:
                try:
                    snapshot = snapshots.get_nowait()
                except queue.Empty:
                    break
                _ds.update(snapshot)
            now = time.perf_counter()
            render_ms = 0.0
            if now-last_render >= DISPLAY_INTERVAL_S:
                render_start = time.perf_counter()
                with _vis.lock:
                    frame = _vis.frame
                if frame is None:
                    frame = np.zeros((480,640,3),np.uint8)
                frame = _resize_letterbox(frame,550,310)
                cv2.putText(frame, f"{_ds.get('mode', 'AEB')} {_ds.get('state', 'IDLE')} | Trial {_ds.get('trial', 0)}",
                            (10,24),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
                if _ds.get("state") == "INIT":
                    label = "Virtual distance" if _ds.get("manual_distance") else "Tape reference"
                    cv2.putText(frame,f"{label}: {_ds.get('reference') or '(enter value)'} m",
                                (10,48),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
                _show(frame,np.zeros((WORLD_HEIGHT,WORLD_WIDTH,3),np.uint8))
                rendered = True
                last_render = now
                render_ms = (time.perf_counter()-render_start)*1000
            poll_start = time.perf_counter()
            key = cv2.waitKey(1)&255
            poll_ms = (time.perf_counter()-poll_start)*1000
            if key == ord("q") or _exit_requested:
                break
            if rendered and cv2.getWindowProperty("AEB System", cv2.WND_PROP_VISIBLE) < 1:
                break
            if key != 255:
                try:
                    keys.put_nowait((time.perf_counter(), key))
                except queue.Full:
                    break  # lost input must stop, not silently ignore an operator command
            try:
                beats.put_nowait((time.perf_counter(), render_ms, poll_ms))
            except queue.Full:
                pass
            stop.wait(GUI_POLL_INTERVAL_S)
    except Exception as exc:
        print(f"[GUI] Display failed: {exc}", flush=True)
    finally:
        stop.set()  # notify control before potentially slow GUI teardown
        _vis.running = False
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
        if vision is not None:
            vision.join(timeout=0.5)
        # Do not wait indefinitely on queue feeder threads after the UI closes.
        for channel in (keys, vision_samples, beats):
            channel.cancel_join_thread()


def _ms(s: float) -> float:
    return s * 1000.0


def print_timing(label: str, timings: dict):
    if not DEBUG_TIMING:
        return

    parts = " | ".join(f"{k}={_ms(v):.2f}ms" for k, v in timings.items())
    print(f"[{label}] {parts} | total={_ms(sum(timings.values())):.2f}ms", flush=True)


def speed_to_motor_pwm(speed_mps: float) -> int:
    """Fixed PWM lookup from calibrated presets. Encoder is read but not used for control."""
    for i, s in enumerate(SPEED_PRESETS_MPS):
        if abs(speed_mps - s) < 0.05:
            return SPEED_PRESETS_PWM[i]
    return 0


def read_wheel_speed_mps() -> float:
    """
    Use the most recent valid Arduino wheel-speed telemetry.
    For the relay firmware, this is the standard T <rpm> <speed_mps> <pulse_count> packet.
    IR packets are optional diagnostics and should not block the main speed source.
    """
    now = time.perf_counter()

    if USE_ARDUINO and _arduino.connected:
        if last_telemetry_time > 0 and (now - last_telemetry_time) <= ARDUINO_TELEMETRY_STALE_SEC:
            return max(float(arduino_speed_mps), 0.0)
        return 0.0

    if ALLOW_RUN_WITHOUT_ARDUINO:
        return max(manual_speed_mps, 0.0)

    return 0.0


def refresh_manual_override_from_telemetry():
    """
    Main manual override source is Arduino analog pedal telemetry.
    Optional backup source is Arduino D7 open-drain output to Pi GPIO.
    """
    global manual_override

    manual_override = bool(pedal_pressed)

    if USE_PEDAL_GPIO_FROM_ARDUINO and _ON_RPI:
        raw = GPIO.input(PIN_PEDAL_FROM_ARDUINO)
        gpio_pressed = (raw == GPIO.LOW) if PEDAL_GPIO_ACTIVE_LOW else (raw == GPIO.HIGH)
        manual_override = manual_override or gpio_pressed


def command_drive_for_state(state: str, requested_speed_mps: float):
    """
    Physical motor policy:
    - RUN / FCW: drive motor according to requested demo speed.
    - PARTIAL / EMERGENCY / STOP / CRASH / manual override: stop drive motor.
    """
    if manual_override:
        stop_drive_motor()
        return

    if state in ("RUN", "FCW"):
        set_drive_speed_mps(requested_speed_mps)
    else:
        stop_drive_motor()


# ============================================================
# Plot
# ============================================================
def plot_results(time_log, distance_log, speed_log, ttc_log, travel_log, stop_req_log, state_log):
    if not time_log:
        return

    fcw_idx = first_state_idx(state_log, "FCW")
    partial_idx = first_state_idx(state_log, "PARTIAL")
    emergency_idx = first_state_idx(state_log, "EMERGENCY")
    stop_idx = first_state_idx(state_log, "STOP")
    crash_idx = first_state_idx(state_log, "CRASH")

    markers = [
        (fcw_idx, "FCW trigger"),
        (partial_idx, "Partial brake"),
        (emergency_idx, "Emergency brake"),
        (stop_idx, "Stop"),
        (crash_idx, "Crash"),
    ]

    def _vlines():
        for idx, lbl in markers:
            if idx is not None:
                plt.axvline(time_log[idx], linestyle="--", label=lbl)

    plt.figure(figsize=(9, 4))
    plt.plot(time_log, distance_log, label="Remaining distance")
    _vlines()
    plt.xlabel("Time (s)")
    plt.ylabel("Distance (m)")
    plt.title("Distance vs Time")
    plt.grid(True)
    plt.legend()

    plt.figure(figsize=(9, 4))
    plt.plot(time_log, speed_log, label="Encoder speed")
    _vlines()
    plt.xlabel("Time (s)")
    plt.ylabel("Speed (m/s)")
    plt.title("Speed vs Time")
    plt.grid(True)
    plt.legend()

    plt.figure(figsize=(9, 4))
    ttc_arr = np.array(ttc_log, dtype=float)
    finite_ttc = ttc_arr[np.isfinite(ttc_arr)]
    y_top = max(float(np.max(finite_ttc)), SAFE_TTC + 0.5) if finite_ttc.size > 0 else SAFE_TTC + 1.0

    plt.axhspan(0, PARTIAL_TTC, color="red", alpha=0.20, label="Emergency")
    plt.axhspan(PARTIAL_TTC, FCW_TTC, color="orange", alpha=0.20, label="Partial")
    plt.axhspan(FCW_TTC, SAFE_TTC, color="yellow", alpha=0.20, label="FCW")
    plt.axhspan(SAFE_TTC, y_top, color="green", alpha=0.12, label="Safe")

    for thresh in (SAFE_TTC, FCW_TTC, PARTIAL_TTC):
        plt.axhline(thresh, linestyle="--", color="blue")

    plt.plot(time_log, ttc_log, color="black", label="TTC")
    _vlines()
    plt.xlabel("Time (s)")
    plt.ylabel("TTC (s)")
    plt.title("TTC vs Time")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    import datetime, os, csv
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.dirname(__file__)

    out_path = os.path.join(out_dir, f"aeb_plot_{ts}.png")
    for n in plt.get_fignums():
        fig = plt.figure(n)
        fig.tight_layout()
        fig.savefig(str(out_path).replace(".png", f"_{n}.png"), dpi=150)
    plt.close("all")
    print(f"[PLOT] Saved to {out_path}", flush=True)

    if _latency_log:
        csv_path = os.path.join(out_dir, f"latency_{ts}.csv")
        fields = ["t_trigger", "tau_electronic_ms", "tau_mechanical_ms", "tau_system_ms",
                  "delta_pulse_us", "phys_deg"]
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(_latency_log)
        print(f"[LATENCY] CSV saved to {csv_path}", flush=True)


# ============================================================
# Main
# ============================================================
# Research mode state machine. Stationary guarded test rig only.
# IR pulses per wheel revolution must match firmware and physical disc.
IR_PPR = 48
STALE_S = 0.5
STOP_HOLD_S = 1.0
STABLE_HOLD_S = 3.0
MAX_TEST_KMH = 20  # selectable test speed limit; --enable-30 enables 30
ABSOLUTE_SPEED_LIMIT_KMH = 100.0  # operator-reported rig rating; never multiply by a margin


STABLE_TOLERANCE = 0.05  # actual measured speed; no target substitution
TRIGGER_TOLERANCE = 0.10  # provisional experimental tolerance after READY


def telemetry_problem(sample=None):
    r = _raw_ir if sample is None else sample
    if _arduino_fault: return str(_arduino_fault)
    if not _arduino.connected: return "Arduino serial disconnected"
    if r is None: return "No complete Arduino T telemetry"
    age = time.perf_counter() - r[0]
    if not 0 <= age <= STALE_S:
        return f"Stale Arduino telemetry: {age:.3f}s (limit {STALE_S}s)"
    if not r[6]: return f"Pedal invalid: ADC={pedal_adc}; check A0 wiring"
    if not 0 <= r[2] <= ABSOLUTE_SPEED_LIMIT_KMH/3.6:
        return f"Wheel speed outside limit: {r[2]*3.6:.2f} km/h"
    return None


def telemetry_ok():
    return telemetry_problem() is None


def export_trial_plots(folder):
    """Offline plots after shutdown, using recorded control samples only."""
    path=folder/"control.csv"
    if not path.exists(): return
    groups={}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if int(row["trial"])>0: groups.setdefault(int(row["trial"]),[]).append(row)
    for trial, rows in groups.items():
        selected=[]
        for row in rows:
            selected.append(row)
            if row["state"] in ("STOP","FAULT"): break
        if len(selected)<2: continue
        t=np.array([float(r["time_s"]) for r in selected]); t-=t[0]
        def values(key):
            return np.array([float(r[key]) if r.get(key) not in (None,"") else np.nan for r in selected])
        fig, axes=plt.subplots(5,1,sharex=True,figsize=(10,12))
        axes[0].plot(t,values("ir_speed_mps")*3.6,label="Filtered wheel speed")
        axes[0].plot(t,values("target_mps")*3.6,"--",label="Selected speed"); axes[0].set_ylabel("km/h equivalent"); axes[0].legend()
        axes[1].plot(t,values("virtual_distance_m")); axes[1].set_ylabel("Virtual gap (m)")
        axes[2].plot(t,values("ttc_s")); axes[2].set_ylabel("TTC (s)")
        for v in (SAFE_TTC,FCW_TTC,PARTIAL_TTC): axes[2].axhline(v,ls="--",alpha=.4)
        axes[3].plot(t,values("pwm_last_sent")); axes[3].set_ylabel("PWM command")
        axes[4].plot(t,values("pedal_percent"),label="Pedal %")
        axes[4].plot(t,np.clip((values("servo_us")-SERVO_AEB_RELEASE_US)/(SERVO_AEB_FULL_US-SERVO_AEB_RELEASE_US)*100, 0, 100),label="Brake command %"); axes[4].set_ylabel("Command (%)"); axes[4].legend()
        prior=None
        for j,r in enumerate(selected):
            st=r["state"]
            if st!=prior and st in ("RUN","FCW","PARTIAL","EMERGENCY","MANUAL","STOP","FAULT"):
                for ax in axes: ax.axvline(t[j],ls=":",alpha=.6)
                axes[0].annotate(st,(t[j],.97),xycoords=("data","axes fraction"),rotation=90,va="top",fontsize=8)
            prior=st
        for ax in axes: ax.grid(alpha=.25)
        axes[-1].set_xlabel("Time from trial recording start (s)")
        fig.tight_layout(); fig.savefig(folder/f"trial_{trial:03d}.png",dpi=140); plt.close(fig)


def main():
    global _rec, _trial, manual_speed_mps, _pending_latency_t, _pedal_trip, _main_heartbeat, MAX_TEST_KMH, BUZZER_TYPE
    if not _ON_RPI:
        raise RuntimeError("Physical Raspberry Pi required")
    parser=argparse.ArgumentParser()
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--gui", dest="gui", action="store_true", help="Enable dashboard (default)")
    display.add_argument("--no-gui", dest="gui", action="store_false", help="Terminal-only display")
    parser.set_defaults(gui=True)
    parser.add_argument("--no-vision", action="store_true", help="Skip YOLO and camera; AEB remains available with --manual-distance")
    parser.add_argument("--enable-30", action="store_true", help="Enable 30 km/h only after verifying rig ratings, guards and independent cutoff")
    parser.add_argument("--manual-distance", action="store_true", help="AEB with operator-entered virtual distance; YOLO display only with GUI unless --no-vision")
    parser.add_argument("--buzzer-type", choices=("passive", "active-high", "active-low"), default=BUZZER_TYPE)
    args=parser.parse_args()
    BUZZER_TYPE = args.buzzer_type
    # Manual distance controls TTC; vision is display-only when GUI is enabled.
    if args.manual_distance and not args.gui:
        args.no_vision = True
    if args.enable_30:
        MAX_TEST_KMH = 30
    if not args.gui and not sys.stdin.isatty():
        raise RuntimeError("Run in an interactive terminal, or use --gui")
    terminal_state=None
    last_terminal_status=0.0
    cv2.setNumThreads(1)  # avoid OpenCV parallel rendering competing with control
    _rec = ResearchRecorder()
    record("settings", kp=_RPM_KP, ki=_RPM_KI, kd=_RPM_KD, smooth_n=_RPM_SMOOTH_N, startup_pwm_per_s=SOFT_START_PWM_RATE, takeover_ratio=TAKEOVER_RATIO, pwm_rise_per_s=PWM_RISE_PER_SECOND, stable_tolerance=STABLE_TOLERANCE, trigger_tolerance=TRIGGER_TOLERANCE,
           wheel_circumference_m=WHEEL_CIRCUMFERENCE_M, ir_ppr=IR_PPR,
           safe_ttc=SAFE_TTC, fcw_ttc=FCW_TTC, partial_ttc=PARTIAL_TTC,
           max_test_kmh=MAX_TEST_KMH, absolute_speed_limit_kmh=ABSOLUTE_SPEED_LIMIT_KMH, stable_hold_s=STABLE_HOLD_S, stop_hold_s=STOP_HOLD_S,
           servo_release_us=SERVO_AEB_RELEASE_US, servo_partial_us=SERVO_AEB_PARTIAL_US, servo_full_us=SERVO_AEB_FULL_US, manual_pedal_start_pct=MANUAL_PEDAL_START_PCT)
    mode, state, strength = ("BRAKE" if args.no_vision and not args.manual_distance else "AEB"), "IDLE", "PARTIAL"
    presets = [k for k in (10,20,30) if k <= MAX_TEST_KMH]
    idx = 0
    stable_since = zero_since = None
    initial = origin_pulses = brake_pulses = None
    reference = ""
    trigger_t = None
    brake_us = SERVO_AEB_RELEASE_US
    brake_mode = ""
    manual_used = False
    collision = False
    active = False
    last_state = None
    pressed_at = [None]*3
    last_ir_seen = None
    last_zero_pulses = None
    completed_stop_pulses = None
    drive_thread = None
    last_display = 0.0
    gui_proc = None
    gui_stop = None
    gui_snapshots = gui_keys = gui_samples = gui_beats = None
    gui_heartbeat = 0.0
    live = None
    vision_stamp = 0.0
    previous_loop = 0.0
    previous_render_ms = 0.0
    previous_gui_ms = 0.0
    vision = None
    setup_done = False
    times, speeds = [], []
    message = "Select speed; START to arm"
    def event(name, detail=""):
        record("events", mode=mode, event=name, detail=detail)
        print("[EVENT]", _trial, name, detail, flush=True)
    def safe_hold():
        set_relay_output(True)
        stop_drive_motor()
        set_servo_us(SERVO_AEB_FULL_US)
        set_warning_output(True)
    def abort(reason):
        nonlocal state, active, message
        safe_hold()
        if active: event("ABORT", reason)
        active = False
        state = "FAULT"
        message = reason
    try:
        setup_gpio(); setup_done = True
        set_relay_output(True)
        if not _arduino.connect(): raise RuntimeError("Arduino connection failed")
        print(f"[CONFIG] vision={'OFF' if args.no_vision else 'ON'} gui={'ON' if args.gui else 'OFF'}", flush=True)
        record("diagnostic_config", vision_enabled=not args.no_vision, gui_enabled=args.gui, main_timeout_s=MAIN_HEARTBEAT_LIMIT_S, telemetry_timeout_s=STALE_S, gui_process=args.gui, gui_timeout_s=GUI_HEARTBEAT_LIMIT_S if args.gui else None, buzzer_type=BUZZER_TYPE)
        if not args.no_vision and args.manual_distance:
            print("[VISION] YOLO display only; TTC uses manual initial distance and wheel pulses.", flush=True)
        if args.no_vision:
            print("[VISION] Disabled. Manual-distance AEB available." if args.manual_distance else "[VISION] Disabled. BRAKE and PEDAL modes only.", flush=True)
        if args.gui:
            # Spawn, not fork: never inherit an open Arduino or pigpio connection.
            ctx = mp.get_context("spawn")
            gui_snapshots = ctx.Queue(maxsize=1)
            gui_keys = ctx.Queue(maxsize=32)
            gui_samples = ctx.Queue(maxsize=64)
            gui_beats = ctx.Queue(maxsize=8)
            gui_stop = ctx.Event()
            gui_proc = ctx.Process(target=_gui_process, name="aeb-display",
                args=(gui_snapshots, gui_keys, gui_samples, gui_beats, gui_stop, not args.no_vision),
                daemon=True)
            # Limit numerical-library worker fanout in the child, leaving CPU for control.
            thread_env = {name: os.environ.get(name) for name in
                          ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
            try:
                for name in thread_env: os.environ[name] = "1"
                gui_proc.start()
            finally:
                for name, old in thread_env.items():
                    if old is None: os.environ.pop(name, None)
                    else: os.environ[name] = old
            print("[GUI] Independent display/YOLO process started.", flush=True)
        else:
            if not args.no_vision:
                vision = threading.Thread(target=_vision_worker, daemon=True); vision.start()
            terminal_state=termios.tcgetattr(sys.stdin.fileno())
            tty.setcbreak(sys.stdin.fileno())
            print("Terminal mode: v speed, m mode, b strength, i start, r reset, SPACE stop, q quit. Type distance in INIT.", flush=True)
        _main_heartbeat = time.perf_counter()
        drive_thread = threading.Thread(target=drive_worker, name="motor-control", daemon=True)
        drive_thread.start()
        while True:
            now = time.perf_counter()
            _main_heartbeat = now
            if previous_loop:
                gap_ms=(now-previous_loop)*1000
                record("loop_timing", gap_ms=gap_ms, previous_render_ms=previous_render_ms, previous_gui_ms=previous_gui_ms, state=state)
                if gap_ms>200 and active:
                    print(f"[TIMING] loop={gap_ms:.1f}ms render={previous_render_ms:.1f}ms GUI={previous_gui_ms:.1f}ms", flush=True)
            previous_loop=now
            previous_render_ms=0.0
            if _drive_fault and state != "FAULT": abort(_drive_fault)
            if _rec.error: raise RuntimeError("Research logging failed: "+_rec.error)
            refresh_manual_override_from_telemetry()
            ir = _raw_ir
            telemetry_issue = telemetry_problem(ir)
            fresh = telemetry_issue is None
            speed = abs(ir[7]*WHEEL_CIRCUMFERENCE_M/60) if ir and fresh else float("nan")
            target = presets[idx]/3.6
            manual_speed_mps = target
            if ir and ir[0] != last_ir_seen:
                last_ir_seen = ir[0]
                if fresh and ir[2] <= 0.05 and ir[3] == last_zero_pulses:
                    if zero_since is None: zero_since = now
                else: zero_since = None
                last_zero_pulses = ir[3]
                if fresh and abs(speed-target) <= target*STABLE_TOLERANCE:
                    if stable_since is None: stable_since = now
                else: stable_since = None
            if not fresh: zero_since = stable_since = None
            stopped = fresh and zero_since is not None and now-zero_since >= STOP_HOLD_S
            stable = fresh and _rpm_phase=="PI" and stable_since is not None and now-stable_since >= STABLE_HOLD_S
            actions = []
            for i,pin in enumerate((PIN_BTN1,PIN_BTN2,PIN_BTN3)):
                down = GPIO.input(pin) == GPIO.LOW
                if down and pressed_at[i] is None:
                    pressed_at[i] = now
                    if i == 2 and active: actions.append("abort")
                elif not down and pressed_at[i] is not None:
                    held = now-pressed_at[i]; pressed_at[i] = None
                    if held >= 0.05:
                        actions.append(("speed","start","reset")[i] if held<2 else ("strength","start","mode")[i])
            gui_start=time.perf_counter()
            key = 255
            if args.gui:
                if gui_stop.is_set() or not gui_proc.is_alive():
                    print("[GUI] Display closed; shutting down.", flush=True)
                    break
                for _ in range(8):
                    try: gui_heartbeat, render_ms, poll_ms = gui_beats.get_nowait()
                    except queue.Empty: break
                    record("gui_timing", sample_time_s=gui_heartbeat-_rec.start,
                           render_ms=render_ms, gui_poll_ms=poll_ms)
                if active and (not gui_heartbeat or now-gui_heartbeat > GUI_HEARTBEAT_LIMIT_S):
                    abort("Display process unresponsive; operator interface unavailable")
                    break
                try:
                    key_stamp, key = gui_keys.get_nowait()
                    if key != 32 and time.perf_counter()-key_stamp > 0.5:
                        key = 255  # never act on a delayed START/reset/speed key
                except queue.Empty: pass
                for _ in range(64):
                    try: stamp, live, track_count = gui_samples.get_nowait()
                    except queue.Empty: break
                    vision_stamp = stamp
                    # Record acquisition time, not when IPC happened to be drained.
                    _rec.q.put(("vision", {"time_s":stamp-_rec.start, "trial":_trial,
                                           "distance_m":live, "track_count":track_count}))
                vision_age = max(0., time.perf_counter()-vision_stamp)
                if not gui_heartbeat or now-gui_heartbeat > GUI_HEARTBEAT_LIMIT_S:
                    actions = [a for a in actions if a != "start"]
                    if key == ord("i"): key = 255
                    message = "Waiting for responsive dashboard"
            else:
                if select.select([sys.stdin], [], [], 0)[0]:
                    ch = sys.stdin.read(1)
                    if ch: key=ord(ch)
                with _vis.lock:
                    live, vision_age = _vis.distance, now-_vis.updated
            previous_gui_ms=(time.perf_counter()-gui_start)*1000
            if key == ord('q') or _exit_requested: break
            keys = {ord('v'):"speed",ord('b'):"strength",ord('i'):"start",ord('r'):"reset",ord('m'):"mode",32:"abort"}
            if key in keys: actions.append(keys[key])
            if state == "INIT":
                if key in map(ord,"0123456789."): reference += chr(key)
                elif key in (8,127): reference = reference[:-1]
            if active and not fresh: abort(telemetry_issue or "Telemetry unavailable")
            if active and state == "SPINUP" and now-_rpm_started>SPINUP_LIMIT_S:
                abort("Spinup time limit; operator trigger not received")
            # Manual pedal in IDLE may exercise servo with drive power cut.
            if state in ("IDLE","INIT") and fresh:
                set_servo_us(manual_pedal_servo_us(pedal_percent) if manual_override else SERVO_AEB_RELEASE_US)
            if active and fresh and (manual_override or (_pedal_trip and not manual_used)):
                if not manual_used: event("PEDAL_PRESS", f"{pedal_percent:.1f}%")
                manual_used=True
                if state not in ("PARTIAL","EMERGENCY","MANUAL","TRIGGER"):
                    brake_mode="MANUAL"; state="TRIGGER"
                # Stop drive immediately, before action processing or GUI rendering.
                set_relay_output(True)
                if _rpm_target>0: stop_drive_motor()
            for action in actions:
                if action == "abort": abort("Operator stop"); continue
                if action in ("reset","mode"):
                    if active: abort("Operator reset"); continue
                    if _drive_fault: message="Restart program after controller fault"; continue
                    if not stopped or manual_override: message=telemetry_issue or ("Release pedal" if manual_override else "Wait for stationary wheel"); continue
                    set_relay_output(True); stop_drive_motor()
                    set_servo_us(SERVO_AEB_RELEASE_US); set_warning_output(False)
                    if action == "mode":
                        mode = ({"BRAKE":"PEDAL","PEDAL":"BRAKE"} if args.no_vision and not args.manual_distance else {"AEB":"BRAKE","BRAKE":"PEDAL","PEDAL":"AEB"})[mode]
                    state="IDLE"; initial=origin_pulses=brake_pulses=trigger_t=None
                    reference=""; collision=False; manual_used=False; _pedal_trip=False; brake_us=SERVO_AEB_RELEASE_US; brake_mode=""; times.clear(); speeds.clear()
                    message="Select speed; START to arm"; continue
                if state == "IDLE" and not active:
                    if action == "speed": idx=(idx+1)%len(presets); target=presets[idx]/3.6
                    elif action == "strength" and mode=="BRAKE":
                        strength="EMERGENCY" if strength=="PARTIAL" else "PARTIAL"
                        selected_us = SERVO_AEB_PARTIAL_US if strength=="PARTIAL" else SERVO_AEB_FULL_US
                        print(f"[SELECT] Brake: {'PARTIAL' if strength=='PARTIAL' else 'FULL (EMERGENCY)'} | {selected_us} us", flush=True)
                    elif action == "start":
                        if not stopped or manual_override: message=telemetry_issue or ("Release pedal" if manual_override else "Wait for stationary wheel"); continue
                        if mode=="AEB": state="INIT"; reference=""; message="Type virtual distance (m), START to confirm" if args.manual_distance else "Type reference distance (m), START to confirm"
                        else: state="SPINUP"
                        if state=="SPINUP":
                            _trial+=1; active=True; stable_since=None; trigger_t=None; collision=False
                            record("trial_start", mode=mode, target_kmh=presets[idx], strength=strength if mode=="BRAKE" else "MANUAL", initial_m=None, reference_m=None, camera_m=None, source="preset_brake" if mode=="BRAKE" else "pedal")
                            event("START"); set_servo_us(SERVO_AEB_RELEASE_US)
                            with _drive_lock:
                                set_drive_speed_mps(target); set_relay_output(False)
                elif action == "start" and state == "INIT":
                    if not stopped or manual_override: message="Cannot start: wait for stationary wheel and released pedal"; continue
                    try: ref=float(reference) if reference else None
                    except ValueError: message="Invalid reference"; continue
                    if ref is not None and (not math.isfinite(ref) or ref<=0): message="Invalid reference"; continue
                    if args.manual_distance:
                        if ref is None:
                            message="Enter a positive virtual distance first"; continue
                        initial=ref
                    else:
                        if live is None or vision_age>1.0: message="Need fresh camera detection"; continue
                        initial=live
                    _trial+=1; active=True; stable_since=None; trigger_t=None; collision=False
                    record("trial_start", mode=mode, target_kmh=presets[idx], strength="AUTO", initial_m=initial, reference_m=ref, camera_m=None if args.manual_distance else live, source="manual_distance" if args.manual_distance else "camera")
                    event("START"); state="SPINUP"; set_servo_us(SERVO_AEB_RELEASE_US)
                    with _drive_lock:
                        set_drive_speed_mps(target); set_relay_output(False)
                elif action == "start" and state in ("SPINUP", "READY"):
                    # Operator may trigger without waiting for the stable-speed hold.
                    if not fresh or manual_override or _pedal_trip or _drive_fault:
                        event("TRIGGER_BLOCKED", "Check telemetry, pedal or drive fault")
                        continue
                    if abs(speed-target) > target*TRIGGER_TOLERANCE:
                        event("TRIGGER_BLOCKED", "Wait until speed is within 10% of target")
                        continue
                    record("trigger_speed", mode=mode, target_mps=target, speed_mps=speed, raw_speed_mps=ir[2])
                    if mode=="BRAKE": state="TRIGGER"; brake_mode=strength
                    elif mode=="PEDAL": state="PEDAL_RUN"; event("SCENARIO_START")
                    else:
                        if not args.manual_distance:
                            if live is None or vision_age>1.0: message="Need fresh camera detection"; continue
                            initial=live
                        origin_pulses=ir[3]; state="RUN"
                        record("scenario_start", camera_m=None if args.manual_distance else initial, reference_m=float(reference) if reference else None, pulses=origin_pulses, speed_mps=speed, initial_m=initial, source="manual_distance" if args.manual_distance else "camera")
                        event("SCENARIO_START")
            if state == "SPINUP":
                if stable:
                    state = "READY"
                    message = "START to trigger"
                else:
                    message = "Press START when speed is within 10% of target"
            elif state == "READY":
                # READY is latched; faults and operator stops still take precedence.
                if fresh and not manual_override and abs(speed-target) <= target*TRIGGER_TOLERANCE:
                    message = "START to trigger"
                else:
                    message = "READY; waiting for speed within 10% to trigger"
            remaining = None; ttc = math.inf
            if active and origin_pulses is not None and fresh:
                remaining=initial-(ir[3]-origin_pulses)*WHEEL_CIRCUMFERENCE_M/IR_PPR
                if remaining<=0 and speed>0.05: collision=True
                ttc=ttc_from(max(remaining,0),speed)
            if state in ("RUN","FCW") and fresh:
                status=ttc_status(ttc)
                if status in ("PARTIAL","EMERGENCY"): brake_mode=status; state="TRIGGER"
                else: state="FCW" if status=="FCW" else "RUN"; set_warning_output(state=="FCW")
            if state=="TRIGGER" and active and fresh:
                trigger_t=time.perf_counter(); brake_pulses=ir[3]; state=brake_mode
                event("BRAKE_DECISION",brake_mode)
                record("brake_trigger", mode=mode, strength=brake_mode, speed_mps=speed, pulses=brake_pulses, ttc_s=ttc if math.isfinite(ttc) else None)
                # Cut propulsion independently of servo power.
                set_relay_output(True); stop_drive_motor()
                brake_us = (SERVO_AEB_PARTIAL_US if brake_mode=="PARTIAL" else SERVO_AEB_FULL_US if brake_mode=="EMERGENCY" else SERVO_AEB_RELEASE_US)
                if manual_override:
                    brake_us=max(brake_us,manual_pedal_servo_us(pedal_percent))
                if brake_mode=="MANUAL" and _pedal_trip and not manual_override:
                    brake_us=SERVO_AEB_FULL_US  # brief tap was detected but position no longer available
                _pending_latency_t=trigger_t
                set_servo_us(brake_us)
                event("BRAKE_COMMAND",brake_mode); set_warning_output(True)
            if active and fresh and state in ("PARTIAL","EMERGENCY","MANUAL"):
                # Automatic braking is latched and may escalate, never downgrade.
                if mode=="AEB" and origin_pulses is not None and state!="EMERGENCY" and ttc_status(ttc)=="EMERGENCY":
                    state=brake_mode="EMERGENCY"; brake_us=SERVO_AEB_FULL_US
                    event("BRAKE_ESCALATION","EMERGENCY")
                elif mode=="AEB" and origin_pulses is not None and state=="MANUAL" and ttc_status(ttc)=="PARTIAL":
                    state=brake_mode="PARTIAL"; event("BRAKE_ESCALATION","PARTIAL")
                auto_us=SERVO_AEB_FULL_US if state=="EMERGENCY" else SERVO_AEB_PARTIAL_US if state=="PARTIAL" else SERVO_AEB_RELEASE_US
                if manual_override:
                    brake_us=max(auto_us,manual_pedal_servo_us(pedal_percent))
                else:
                    brake_us=max(auto_us,brake_us)  # hold last request on release; no automatic restart
                set_servo_us(brake_us)
            if _relay_open_after is not None and now>=_relay_open_after:
                cancel_relay_cut(); set_relay_output(True)
            if active and state in ("PARTIAL","EMERGENCY","MANUAL") and stopped and trigger_t is not None and now-trigger_t>=STOP_HOLD_S:
                event("STOP_CONFIRMED", "virtual_collision" if collision else "no_virtual_collision")
                record("trial_end", mode=mode, strength=brake_mode, stop_pulses=ir[3], scenario_start_pulses=origin_pulses, first_brake_pulses=brake_pulses, reference_m=float(reference) if reference else None, initial_camera_m=None if args.manual_distance else initial, initial_distance_m=initial, distance_source=("manual_distance" if args.manual_distance else "camera") if mode=="AEB" else None, first_zero_observed_s=zero_since-_rec.start if zero_since is not None else None, equivalent_distance_m=(ir[3]-brake_pulses)*WHEEL_CIRCUMFERENCE_M/IR_PPR, collision=collision if mode=="AEB" and origin_pulses is not None else None, manual_used=manual_used, duration_s=now-trigger_t)
                active=False; state="STOP"
                completed_stop_pulses = ir[3]
                message="Saved; brake held until pedal released"
            if state == "STOP" and completed_stop_pulses is not None:
                if not fresh or ir[3] != completed_stop_pulses or ir[1] != 0:
                    abort("Telemetry lost or wheel movement detected after stop")
                elif (stopped and not manual_override and not ir[5]
                      and _relay_command is True and _rpm_target == 0
                      and _arduino.last_pwm == 0):
                    if _last_servo_pulse_us != SERVO_AEB_RELEASE_US:
                        set_servo_us(SERVO_AEB_RELEASE_US)
                        event("BRAKE_RELEASE", "500 us after confirmed stop")
                    set_warning_output(False)
                    message="Saved; brake released; RESET for next trial"
                elif manual_override or ir[5]:
                    set_servo_us(max(brake_us, manual_pedal_servo_us(pedal_percent)))
                    message="Saved; release pedal to release brake"
            if active and trigger_t is not None and now-trigger_t>20.0: abort("Wheel failed to stop within observation limit")
            if active and now-_rpm_started>60.0: abort("Trial time limit")
            if state=="FAULT": cancel_relay_cut()
            # RPM control runs in drive_worker; the main loop owns AEB decisions only.
            if state!=last_state: event("STATE",state); last_state=state
            record("control", mode=mode,state=state,target_mps=target, sample_time_s=ir[0]-_rec.start if ir else None, scenario_travel_m=(ir[3]-origin_pulses)*WHEEL_CIRCUMFERENCE_M/IR_PPR if ir and origin_pulses is not None else None,ir_speed_mps=speed if fresh else None,raw_wheel_speed_mps=ir[2] if fresh else None,ir_pulses=ir[3] if ir else None,wheel_rpm=_enc_rpm_smoothed,controller_phase=_rpm_phase,pwm_last_sent=_arduino.last_pwm,servo_us=_last_servo_pulse_us,relay_cut_command=_relay_command,camera_distance_m=live,vision_age_s=vision_age,virtual_distance_m=remaining,ttc_s=ttc if math.isfinite(ttc) else None,pedal_percent=pedal_percent,pedal_pressed=manual_override,pedal_valid=_pedal_valid,telemetry_valid=fresh,telemetry_issue=telemetry_issue or "",stable=stable,collision=collision)
            times.append(now-_rec.start); speeds.append(speed if fresh else 0.0)
            times=times[-1000:]; speeds=speeds[-1000:]
            _ds.update(manual_distance=args.manual_distance, display_camera_distance=live if vision_age<=1.0 else None)
            _ds.update(state=state,heading=f"{mode} | {strength if mode=='BRAKE' else 'AUTO'} | {message}"[:75],current_speed=speed if fresh else 0,manual_speed_mps=target,virtual_distance=remaining,ttc=ttc,brake_on=(_last_servo_pulse_us is not None and _last_servo_pulse_us > SERVO_AEB_RELEASE_US) or manual_override,warning_on=bool(_warning_command),brake_level=0 if _last_servo_pulse_us is None else min(1,max(0,(_last_servo_pulse_us-SERVO_AEB_RELEASE_US)/(SERVO_AEB_FULL_US-SERVO_AEB_RELEASE_US))),manual_override=manual_override,pedal_percent=pedal_percent,time_log=times,speed_log=speeds,locked_initial_distance=initial,robot_z=initial-remaining if initial is not None and remaining is not None else 0)
            if now-last_terminal_status>=1.0:
                print(f"[STATUS] {mode} {state} trial={_trial} brake={strength if mode=='BRAKE' else ('MANUAL' if mode=='PEDAL' else 'AUTO')} servo={_last_servo_pulse_us}us target={target*3.6:.1f}km/h RPM={_enc_rpm_smoothed:.1f} PWM={_arduino.last_pwm} pulses={ir[3] if ir else None} pedal={pedal_percent:.1f}% relay_cut={_relay_command} reference={reference} camera={live} | {message}", flush=True)
                last_terminal_status=now
            if args.gui and now-last_display >= DISPLAY_INTERVAL_S:
                # Never wait for a display frame. If UI is busy, skip a snapshot.
                _ds.update(mode=mode, trial=_trial, reference=reference)
                try:
                    gui_snapshots.put_nowait(dict(_ds, time_log=list(times), speed_log=list(speeds)))
                except queue.Full:
                    pass
                last_display=now
            time.sleep(.01)
    except KeyboardInterrupt:
        print("\n[SHUTDOWN] Ctrl+C received.", flush=True)
    finally:
        _drive_shutdown.set()
        _vis.running = False
        # First remove propulsion; GUI cleanup must not precede the stop.
        if setup_done:
            try:
                set_relay_output(True)
                safe_hold()
            except Exception as exc:
                print(f"[SHUTDOWN] Stop/hold error: {exc}", flush=True)
        if active:
            event("ABORT", "Program exit")
        if drive_thread is not None:
            drive_thread.join(timeout=2.0)
        # Stop UI only after cutting propulsion. Never wait indefinitely for Qt/YOLO.
        if gui_stop is not None:
            gui_stop.set()
        if gui_proc is not None and gui_proc.pid is not None:
            gui_proc.join(timeout=1.5)
            if gui_proc.is_alive():
                gui_proc.terminate()
                gui_proc.join(timeout=1.0)
            if gui_proc.is_alive():
                gui_proc.kill()
                gui_proc.join(timeout=1.0)
        for channel in (gui_snapshots, gui_keys, gui_samples, gui_beats):
            if channel is not None:
                channel.cancel_join_thread()
                channel.close()
        if terminal_state is not None:
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, terminal_state)
        if setup_done:
            released = False
            try:
                if drive_thread is not None and drive_thread.is_alive():
                    raise RuntimeError("Motor-control thread did not stop")
                set_relay_output(True)
                if not _arduino.send_line("STOP"):
                    raise RuntimeError("Arduino STOP command failed")
                _arduino.last_pwm = 0
                if not _USE_PIGPIO:
                    print("[SHUTDOWN] Persistent release requires pigpio; brake held.", flush=True)
                else:
                    # No typed confirmation. Require fresh stationary telemetry after STOP.
                    deadline = time.monotonic() + SHUTDOWN_STOP_TIMEOUT_S
                    zero_start = None
                    last_sample = time.perf_counter()
                    last_pulses = None
                    print("[SHUTDOWN] Checking stationary wheel and released pedal...", flush=True)
                    while time.monotonic() < deadline:
                        sample = _raw_ir
                        now = time.perf_counter()
                        if (sample is None or not _arduino.connected or _arduino_fault
                                or not 0 <= now-sample[0] <= STALE_S
                                or not sample[6] or sample[5] or _relay_command is not True):
                            zero_start = None
                            last_pulses = None
                        elif sample[0] > last_sample:
                            if sample[1] == 0 and sample[3] == last_pulses:
                                if zero_start is None:
                                    zero_start = sample[0]
                                if sample[0]-zero_start >= STOP_HOLD_S:
                                    set_servo_us(SERVO_AEB_RELEASE_US)
                                    # Verify the commanded pulse at the pigpio backend.
                                    if _pigpio_pi.get_servo_pulsewidth(PIN_SERVO) != SERVO_AEB_RELEASE_US:
                                        raise RuntimeError("Release pulse readback mismatch")
                                    # Keep checking during servo travel; reapply if movement or invalid data appears.
                                    settle_until = time.monotonic() + 1.5
                                    while time.monotonic() < settle_until:
                                        check = _raw_ir
                                        if (telemetry_problem(check) or check[1] != 0
                                                or check[3] != last_pulses or check[5]
                                                or _relay_command is not True):
                                            raise RuntimeError("Movement or invalid telemetry during release")
                                        time.sleep(0.02)
                                    released = True
                                    set_warning_output(False)
                                    print("[SHUTDOWN] Released to 500 us; PWM remains active.", flush=True)
                                    break
                            else:#
                                zero_start = None
                            last_pulses = sample[3]
                            last_sample = sample[0]
                        time.sleep(0.02)
                    if not released:
                        print("[SHUTDOWN] Stationary/pedal confirmation failed; brake held.", flush=True)
            except (Exception, KeyboardInterrupt) as exc:
                print(f"[SHUTDOWN] Release cancelled: {exc}", flush=True)
            if not released:
                try:
                    set_servo_us(SERVO_AEB_FULL_US)
                except Exception as exc:
                    print(f"[SHUTDOWN] Brake hold failed: {exc}", flush=True)
        if setup_done:
            try:
                set_warning_output(False)
                if _buzzer_pwm is not None:
                    _buzzer_pwm.stop()
            except Exception as exc:
                print(f"[SHUTDOWN] Buzzer cleanup: {exc}", flush=True)
        _arduino.close()
        if vision:
            vision.join(timeout=1)
        # Leave pigpiod and relay output active; never GPIO.cleanup() here.
        _rec.close()
        try:
            export_trial_plots(_rec.folder)
        except Exception as exc:
            print("[PLOT] Failed:", exc, flush=True)

if __name__ == "__main__":
    main()
