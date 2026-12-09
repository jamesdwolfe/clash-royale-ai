from __future__ import annotations

from dataclasses import dataclass
import copy
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import threading
import time

import cv2
import numpy as np
import torch

from royale.adb_stream import capture_screenshot, UnsupportedExec
from royale import action_confirmation
from royale.decision_timing import DecisionTiming
from royale.board_vision import BoardPerception
from royale.cards import base_card, play_details
from royale.contracts import COSTS, DECK, History, action_label, decode_action, legal_mask
from royale.learning import choose_actions, load_checkpoint
from royale.latency import Latency
from royale.mumu import bundled_adb, instances, select_instance
from royale.spell_targeting import CARD_DRAG_SECONDS, with_live_timing
from royale.store import WORKSPACE, atomic_json, event, identifier, read_json, sha256, utc
from royale.vision import Profile, battle_ready, critical_ready, perceive, save_templates

NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
CONFIRMATION_TIMEOUT = 5.0
CONFIRMATION_RESYNC_AFTER = 8.0
FRESH_FRAME_GRACE = 5.0
BOARD_FAMILIES = ("all", "competitive", "combined")


def local_serial(serial: str) -> bool:
    if re.fullmatch(r"emulator-\d{4,5}", serial):
        return True
    match = re.fullmatch(r"127\.0\.0\.1:(\d{1,5})", serial)
    return bool(match and 1024 <= int(match.group(1)) <= 65535)


def adb_path():
    return bundled_adb()


def decode_raw_frame(raw):
    if len(raw) < 12:
        raise ValueError("Truncated raw screenshot")
    width, height, pixel_format = struct.unpack("<III", raw[:12])
    if not 1 <= width <= 4096 or not 1 <= height <= 4096 or pixel_format not in (1, 2, 3):
        raise ValueError("Unsupported raw screenshot format")
    channels = 3 if pixel_format == 3 else 4
    offset = len(raw) - width * height * channels
    if offset not in (12, 16):
        raise ValueError("Raw screenshot size mismatch")
    image = np.frombuffer(raw, np.uint8, offset=offset).reshape(height, width, channels)
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR if channels == 3 else cv2.COLOR_RGBA2BGR)


class ADB:
    """One manager-verified MuMu guest. USB and generic Android targets are never selected."""
    def __init__(self, executable=None):
        self.executable = executable or adb_path()
        self.serial = None
        self.instance = None
        self.capture_backend = "socket-raw"

    def command(self, args):
        if not self.executable:
            raise ValueError("MuMu ADB missing. Set ROYALE_MUMU_HOME to your MuMu install folder.")
        return [self.executable, "-H", "127.0.0.1", "-P", "5037", *args]

    def run(self, args, timeout=3):
        return subprocess.run(self.command(args), capture_output=True, timeout=timeout,
                              check=True, creationflags=NO_WINDOW).stdout

    def devices(self):
        return instances()

    def _transports(self):
        output = self.run(["devices", "-l"]).decode(errors="replace")
        return [{"serial": parts[0], "status": parts[1]}
                for line in output.splitlines()[1:] if len(parts := line.split()) >= 2]

    def connect(self, selector=None):
        self.serial, self.instance = None, None
        value = str(selector).strip() if selector is not None else "auto"
        if (value not in ("", "auto") and not value.isdecimal()
                and not re.fullmatch(r"mumu:\d+", value) and not local_serial(value)):
            raise ValueError("Select a local MuMu instance index. Physical Android devices are unsupported.")
        selected = select_instance(self.devices(), value)
        serial = selected["serial"]
        self.run(["connect", serial])
        if not any(d["serial"] == serial and d["status"] == "device" for d in self._transports()):
            raise ValueError(f"MuMu #{selected['index']} is unavailable. Enable its local ADB connection.")
        self.serial, self.instance = serial, dict(selected)

    def _target(self):
        if not self.instance or not self.serial or self.serial != self.instance["serial"]:
            raise ValueError("No verified MuMu instance selected")
        return ["-s", self.serial]

    def capture(self):
        self._target()
        if self.capture_backend in ("socket-raw", "socket-png"):
            png = self.capture_backend == "socket-png"
            try:
                raw = capture_screenshot(self.serial, png=png)
            except UnsupportedExec:
                self.capture_backend = "png-fallback" if png else "raw"
            else:
                if png:
                    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                    if frame is None:
                        raise ValueError("ADB returned an invalid screenshot")
                    return frame
                try:
                    return decode_raw_frame(raw)
                except ValueError:
                    self.capture_backend = "png-fallback"
        if self.capture_backend == "raw":
            raw = self.run([*self._target(), "exec-out", "screencap"], timeout=2)
            try:
                return decode_raw_frame(raw)
            except ValueError:
                self.capture_backend = "png-fallback"
        raw = self.run([*self._target(), "exec-out", "screencap", "-p"], timeout=2)
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("ADB returned an invalid screenshot")
        return frame

    def dispatch(self, start, end):
        # Spawn under the controller lock; waiting for completion happens outside that lock.
        return subprocess.Popen(self.command([*self._target(), "shell", "input", "swipe",
                                              str(start[0]), str(start[1]), str(end[0]), str(end[1]),
                                              str(round(CARD_DRAG_SECONDS * 1000))]),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=NO_WINDOW)

    def dispatch_tap(self, point):
        return subprocess.Popen(self.command([*self._target(), "shell", "input", "tap",
                                              str(point[0]), str(point[1])]),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=NO_WINDOW)


@dataclass
class Frame:
    id: int
    captured: float
    image: np.ndarray


class Controller:
    def __init__(self, adapter=None):
        self.adapter = adapter or ADB()
        self.lock = threading.RLock()
        self.state = "disconnected"
        self.armed = False
        self.experimental_inputs = False
        self.arm_request = None
        self.running = False
        self.frame = None
        self.observation = None
        self.profile = None
        self.profile_dir = None
        self.perception = None
        self.model = None
        self.model_family = "baseline"
        self.checkpoint = None
        self.generation = 0
        self.pending = None
        self.gesture_process = None
        self.gesture_thread = None
        self.latency = Latency()
        self.decision_timing = DecisionTiming()
        self.last_dispatch_frame = None
        self.last_trusted_capture = None
        self.thread = None
        self.shutdown = threading.Event()
        self.history = History(enemy_known=False)
        self.started = time.monotonic()
        self.last_decision = None
        self.session_id = None
        self.last_error = None
        self.captures = 0
        self.confirmed = 0
        self.hand_ready_watch = None
        self.rejected = 0
        self.record_frames = False
        self.match_result = None
        self.result_candidate = None
        self.result_reader = None
        self.result_attempts = 0
        self.result_watch_started = None
        self.last_result_check = 0.
        self.session_confirmed_base = 0
        self.input_faults = []
        self.autoplay_authorization = None
        self.autoplay_target = None
        self.autoplay_paused = True
        self.autoplay_pause_reason = None
        self.autoplay_available = lambda: True
        self.play_again_reader = None
        self.play_again_error = None
        self.play_again_candidate = None
        self.play_again_clicked = False
        self.last_play_again_check = -float("inf")

    def log(self, kind, message, **data):
        record = event(kind, message, session_id=self.session_id, **data)
        if self.session_id:
            directory = WORKSPACE / "sessions" / self.session_id
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / "events.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

    def record_observation(self, frame, observation, phase, decision=None):
        if (not self.record_frames and phase not in ("result", "result_candidate", "result_unverified")) or not self.session_id:
            return
        directory = WORKSPACE / "sessions" / self.session_id / "observations"
        directory.mkdir(parents=True, exist_ok=True)
        image_path = directory / f"{frame.id:06d}.jpg"
        if not image_path.exists():
            success, encoded = cv2.imencode(".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not success:
                raise ValueError("Unable to record action evidence")
            image_path.write_bytes(encoded.tobytes())
        atomic_json(directory / f"{frame.id:06d}-{phase}.json", {
            "frame_id": frame.id, "captured": frame.captured, "saved_at": utc(),
            "image": image_path.name, "image_sha256": sha256(image_path),
            "phase": phase, "observation": observation, "decision": decision,
            "label_source": "perception predictions, not reviewed ground truth",
        })

    def observe_result(self, frame, observation):
        with self.lock:
            if observation and observation.get("battle"):
                self.result_attempts = 0
                self.result_watch_started = None
                self.result_candidate = None
                return
            if (not self.session_id or self.match_result or not observation
                    or observation.get("battle") or not self.profile_dir
                    or not (self.profile_dir / "practice-navigation.json").exists()
                    or time.monotonic() - self.last_result_check < .75):
                return
            now = time.monotonic()
            if self.result_watch_started is None:
                self.result_watch_started = now
            # End-of-match banners and crown animations can outlast eight reads.
            if now - self.result_watch_started > 60:
                return
            self.result_attempts += 1
            self.last_result_check = time.monotonic()
            session_id, generation = self.session_id, self.generation
        try:
            if self.result_reader is None:
                from royale.outcomes import ResultReader
                self.result_reader = ResultReader(self.profile_dir)
            reading = self.result_reader.read(frame.image)
        except Exception as exc:
            if self.result_attempts == 1:
                self.log("result", f"Result OCR unavailable: {exc}")
            return
        with self.lock:
            if session_id != self.session_id or generation != self.generation:
                return
            if reading:
                self.record_observation(frame, observation, "result_candidate")
            previous = self.result_candidate
            self.result_candidate = {"reading": reading, "frame": frame.id, "captured": frame.captured}
            if (not reading or not previous or not previous["reading"]
                    or previous["reading"]["outcome"] != reading["outcome"]
                    or frame.id <= previous["frame"] or not 0 < frame.captured - previous["captured"] <= 3):
                return
            self.match_result = {**reading, "frame_ids": [previous["frame"], frame.id],
                                 "input_stop_reason": self.last_error or (
                                     self.input_faults[-1]["reason"] if self.input_faults else None),
                                 "input_faults": copy.deepcopy(self.input_faults),
                                 "confirmed_actions": self.confirmed - self.session_confirmed_base,
                                 "win_rate": None}
            self.armed = self.experimental_inputs = self.running = False
            self.arm_request = self.pending = None
            self.generation += 1
            if self.autoplay_pause_reason == "battle_end":
                self.autoplay_paused = False
                self.autoplay_pause_reason = None
            if not self.last_error or self.last_error.startswith("Battle screen not recognized"):
                self.state, self.last_error = "finished", None
            self.record_observation(frame, observation, "result")
            image_path = WORKSPACE / "sessions" / self.session_id / "observations" / f"{frame.id:06d}.jpg"
            self.match_result.update(result_image=str(image_path), image_sha256=sha256(image_path))
            session_path = WORKSPACE / "sessions" / self.session_id / "session.json"
            session = read_json(session_path, {})
            self.match_result.update(input_mode=session.get("input_mode", "off"),
                                     first_arm_elapsed=session.get("first_arm_elapsed"))
            session.update(outcome=reading["outcome"], result=self.match_result, completed_at=utc(),
                           latency=self.latency.report(), decision_timing=self.decision_timing.summary())
            atomic_json(session_path, session)
            atomic_json(WORKSPACE / "exports" / "latest-live-result.json",
                        {"session_id": self.session_id, "model": self.checkpoint,
                         "profile": self.profile_dir.name, **self.match_result})
            self.log("result", f"{reading['outcome'].upper()} / visible result / "
                     f"{self.match_result['confirmed_actions']} confirmed actions")

    def stop(self, reason="Stopped by operator", *, pause_autoplay=True):
        with self.lock:
            self.generation += 1
            self.play_again_candidate = None
            if pause_autoplay:
                self.autoplay_paused = True
                self.autoplay_pause_reason = "operator"
            self.armed = False
            self.experimental_inputs = False
            self.arm_request = None
            self.running = False
            self.state = "ready" if self.adapter.serial else "disconnected"
            self.pending = None
            self.hand_ready_watch = None
            if self.model_family in ("competitive", "combined") and self.model:
                self.model.reset()
            if self.session_id:
                path = WORKSPACE / "sessions" / self.session_id / "session.json"
                session = read_json(path, {})
                session["latency"] = self.latency.report()
                session["decision_timing"] = self.decision_timing.summary()
                atomic_json(path, session)
            self.log("control", reason)
        return self.status()

    def _autoplay_target_matches(self):
        selected = getattr(self.adapter, "instance", None)
        target = (self.adapter.serial, selected["index"] if selected else None)
        return bool(self.autoplay_authorization and target == self.autoplay_target and self.profile
                    and self.adapter.serial == self.profile.serial
                    and (not self.frame or self.frame.image.shape[:2]
                         == (self.profile.height, self.profile.width)))

    def _continuous_autoplay(self):
        return self._autoplay_target_matches() and not self.autoplay_paused

    def _hold_pending(self, reason):
        """Keep the action and start intent, but suspend all touch input during recovery."""
        if not self.pending or not self._continuous_autoplay():
            return False
        if not self.pending.get("recovering"):
            self.pending["original_reason"] = self.pending["decision"].get("reason")
            self.log("control", "Automatic play waiting for action evidence; " + reason)
        self.pending["recovering"] = True
        self.pending["decision"].update(state="awaiting_confirmation", reason=reason)
        self.armed = self.experimental_inputs = False
        self.arm_request = None
        self.state, self.last_error = "recovering", None
        return True

    def _wait_for_observation(self, reason):
        """Suspend touch input without cancelling the operator's continuous-play intent."""
        with self.lock:
            if not self.autoplay_authorization or self.autoplay_paused:
                return False
            selected = getattr(self.adapter, "instance", None)
            target = (self.adapter.serial, selected["index"] if selected else None)
            if (target != self.autoplay_target or not self.profile
                    or self.adapter.serial != self.profile.serial
                    or self.frame and self.frame.image.shape[:2] != (self.profile.height, self.profile.width)):
                return False
            battle_visible = bool(self.observation and self.observation.get("battle"))
            reviewed_menu = (self.observation or {}).get("screen") in (
                "result", "lobby", "practice_menu", "training_confirm")
            if self.pending and (battle_visible or not reviewed_menu):
                # An unknown frame is not proof that an unresolved action's match ended.
                return self._hold_pending(reason)
            if not battle_visible:
                self.stop("Battle unavailable; autoplay waiting for the next game", pause_autoplay=False)
                self.state = "watching"
            else:
                # Keep the same match/session through temporary hand, elixir or frame gaps.
                self.generation += 1
                self.armed = self.experimental_inputs = False
                self.arm_request = None
                self.state = "dry_run" if self.running else "watching"
                self.log("control", "Observation unavailable; autoplay waiting for a fresh valid frame")
            self.last_error = None
            self.last_decision = {"action_id": 0, "action": "WAIT", "card": None, "tile": None,
                                  "state": "blocked", "reason": reason,
                                  "frame_id": self.frame.id if self.frame else None}
            return True

    def _recoverable_observation_problem(self, problem):
        if problem in ("Frame is stale", "Hand recognition is uncertain", "Elixir is unknown",
                       "Perception is uncertain", "Frame and perception are not aligned"):
            return True
        obs = self.observation or {}
        if obs.get("deck_mismatch") and problem == (obs.get("reason") or "Deck recognition is uncertain"):
            return True
        if self.observation and not self.observation.get("battle"):
            from royale.practice import screen_notice
            return problem == screen_notice(self.observation.get("screen"))
        return False

    def fault(self, reason):
        with self.lock:
            if self.session_id and (self.armed or self.running):
                self.input_faults.append({"time": utc(), "reason": reason,
                                          "frame_id": self.frame.id if self.frame else None,
                                          "clock": copy.deepcopy((self.observation or {}).get("clock"))})
            self.stop(reason)
            self.autoplay_pause_reason = ("battle_end" if reason.startswith("Battle screen not recognized")
                                          else "fault")
            self.state = "fault"
            self.last_error = reason
            if self.session_id:
                path = WORKSPACE / "sessions" / self.session_id / "session.json"
                session = read_json(path, {})
                session["input_faults"] = copy.deepcopy(self.input_faults)
                atomic_json(path, session)

    def connect(self, serial=None):
        self.stop("Connection changed; disarmed")
        self.shutdown.set()
        if self.thread:
            self.thread.join(timeout=4)
            if self.thread.is_alive():
                raise ValueError("Previous capture worker has not stopped; reconnect after it exits")
        try:
            self.adapter.connect(serial)
        except Exception as exc:
            with self.lock:
                self.frame, self.observation, self.profile = None, None, None
                self.profile_dir, self.perception = None, None
                self.state, self.last_error = "disconnected", str(exc)
            raise
        with self.lock:
            self.frame, self.observation, self.profile = None, None, None
            self.profile_dir, self.perception = None, None
            self.state = "connected"
            self.last_error = None
        self.shutdown.clear()
        self.thread = threading.Thread(target=self.capture_loop, daemon=True, name="mumu-capture")
        self.thread.start()
        selected = getattr(self.adapter, "instance", None)
        label = f"MuMu #{selected['index']}" if selected else "MuMu"
        self.log("emulator", f"{label} / {self.adapter.serial} / capture only")

    def capture_loop(self):
        capture_failures = 0
        capture_error = None
        while not self.shutdown.is_set():
            start = time.monotonic()
            try:
                try:
                    image = self.adapter.capture()
                    capture_ms = (time.monotonic() - start) * 1000
                except (subprocess.TimeoutExpired, subprocess.CalledProcessError, OSError) as exc:
                    capture_failures += 1
                    with self.lock:
                        resume_autoplay = self._continuous_autoplay()
                        attempts = (f"{capture_failures}, automatic recovery" if resume_autoplay
                                    else f"{capture_failures}/3")
                        capture_error = f"Capture failed ({attempts}); inputs off: {exc}"
                        if resume_autoplay:
                            if not self._hold_pending(capture_error):
                                self.stop(capture_error, pause_autoplay=False)
                                self.state, self.last_error = "watching", None
                        else:
                            self.fault(capture_error)
                    if capture_failures >= 3 and not self._continuous_autoplay():
                        break
                    if self.shutdown.wait(min(2., .5 * capture_failures)):
                        self.stop("Capture retry cancelled")
                        break
                    continue
                with self.lock:
                    # Perception consumes the ID even if a profile change discards its result.
                    self.captures += 1
                    frame = Frame(self.captures, start, image)
                    profile, directory, perception = self.profile, self.profile_dir, self.perception
                perception_started = time.monotonic()
                if not profile:
                    observation = None
                elif perception:
                    observation = perception.process(image, frame.id, start)
                else:
                    observation = perceive(image, profile, directory)
                if observation is not None:
                    observation["capture_ms"] = round(capture_ms, 2)
                    observation["perception_ms"] = round((time.monotonic() - perception_started) * 1000, 2)
                    self.latency.add("capture_ms", capture_ms)
                    self.latency.add("perception_ms", observation["perception_ms"])
                    self.latency.add("observation_age_ms", (time.monotonic() - start) * 1000)
                    for stage, milliseconds in observation.get("perception_stages", {}).items():
                        self.latency.add(stage, milliseconds)
                with self.lock:
                    if self.profile is not profile or self.perception is not perception:
                        continue
                    self.frame = frame
                    self.observation = observation
                    if (self.hand_ready_watch and observation and observation.get("valid")
                            and critical_ready(observation)):
                        self.latency.add("post_action_hand_ready_ms",
                                         max(0., frame.captured - self.hand_ready_watch["dispatched_at"]) * 1000)
                        self.hand_ready_watch = None
                    if (observation and observation.get("valid") and critical_ready(observation)
                            and time.monotonic() - start <= .5):
                        self.last_trusted_capture = start
                    if capture_failures:
                        if self.state == "fault" and self.last_error == capture_error:
                            self.state = "ready" if profile else "connected"
                            self.last_error = None
                        capture_failures = 0
                        recovery = ("automatic play waiting for a valid battle"
                                    if self.autoplay_authorization and not self.autoplay_paused
                                    else "inputs remain off")
                        self.log("emulator", f"Capture recovered; {recovery}")
                    # Card cycling may briefly obscure the hand after a dispatched play.
                    # No further input is allowed until confirmation completes.
                    transitioning = self.pending and observation and observation.get("battle")
                    if self.armed and ((time.monotonic() - start > .5 and not self._freshness_grace())
                                       or not observation or (not observation.get("battle")
                                                              and not self._transition_grace())
                                       or (not observation["valid"] and not transitioning
                                           and not self._perception_grace()
                                           and not self._transition_grace())):
                        age = time.monotonic() - start
                        reason = (f"Frame stale ({age * 1000:.0f}ms, capture {capture_ms:.0f}ms)"
                                  if age > .5 else "Battle screen not recognized"
                                  if not observation or not observation.get("battle")
                                  else "Perception invalid: " + observation.get("reason", "unknown"))
                        if not self._wait_for_observation(reason):
                            self.record_observation(frame, observation, "gate_fault")
                            self.fault(reason + "; disarmed")
                    self._autoplay_when_ready()
                    self._arm_when_ready()
                self.confirm()
                if self.running and self.observation is not None:
                    self.step()
                with self.lock:
                    if self.session_id and self.frame is frame:
                        self.decision_timing.observe(observation, frame.captured, self.last_decision,
                                                     pending=self.pending is not None)
                self.observe_result(frame, observation)
                self._play_again_when_ready()
            except Exception as exc:
                self.fault(f"Capture/inference failed: {exc}")
                break
            self.shutdown.wait(max(0, .2 - (time.monotonic() - start)))

    def calibrate(self, profile: Profile, frame_id):
        self.stop("Calibration changed; disarmed")
        with self.lock:
            if not self.frame or frame_id != self.frame.id:
                raise ValueError("Freeze a current frame for calibration before saving")
            if profile.serial != self.adapter.serial:
                raise ValueError("Profile belongs to another device")
            if self.frame.image.shape[:2] != (profile.height, profile.width):
                raise ValueError("Profile resolution mismatch")
            directory = WORKSPACE / "profiles" / identifier("profile")
            save_templates(self.frame.image, profile, directory)
            atomic_json(directory / "profile.json", profile.model_dump())
            self.profile, self.profile_dir = profile, directory
            self.perception = BoardPerception(profile, directory)
            self.result_reader = None
            self.state = "ready"
            self.log("calibration", "Profile saved; real held-out vision validation required before arming",
                     profile_id=directory.name)
            return directory.name

    def load_profile(self, profile_id):
        from royale.store import contained
        directory = contained(WORKSPACE / "profiles", profile_id)
        profile = Profile(**read_json(directory / "profile.json"))
        if profile.serial != self.adapter.serial:
            raise ValueError("Profile serial does not match selected device")
        self.stop("Profile loaded; disarmed")
        with self.lock:
            if self.model and self.model_family in BOARD_FAMILIES:
                self.model.validate_profile(profile)
            elif self.model and profile.deck != list(DECK):
                self.model, self.checkpoint = None, None
            self.profile, self.profile_dir = profile, directory
            self.perception = BoardPerception(profile, directory)
            self.result_reader = None
            self.observation = None
        return profile

    def detected_deck(self):
        """Return a fresh, complete suggestion without changing configuration or input state."""
        with self.lock:
            obs = self.observation or {}
            detected = obs.get("detected_deck") or {}
            if (not self.frame or time.monotonic() - self.frame.captured > 2
                    or obs.get("frame_id") != self.frame.id or not obs.get("battle")
                    or detected.get("source") != "temporally_confirmed_visible_cards"):
                raise ValueError("No fresh battle deck evidence; enter the eight cards with d")
            if detected.get("conflict"):
                raise ValueError("Conflicting deck readings; enter the eight cards with d")
            cards = detected.get("cards", [])
            if not detected.get("complete") or len(cards) != 8:
                raise ValueError(f"Only {len(cards)}/8 cards detected; cycle cards manually or set the deck with d")
            from royale.cards import validate_deck
            return validate_deck(cards)

    def configure_placement(self, mode, reference=None):
        """Session-only positioning override; changing it always disarms input first."""
        self.stop("Positioning configuration changed; disarmed")
        with self.lock:
            if not self.profile or not self.model or self.model_family != "all":
                raise ValueError("Load a profile and an all-deck replay model before positioning")
            settings = self.profile.model_dump()
            settings.update(placement_mode=mode,
                            placement_checkpoint=reference or self.profile.placement_checkpoint)
            profile = Profile.model_validate(settings)
            self.model.validate_profile(profile)
            if mode != "baseline" and (
                    getattr(self.model, "placement_predictor", None) is None
                    or getattr(self.model, "placement_load_error", None)):
                raise ValueError(getattr(self.model, "placement_load_error", None)
                                 or "Placement checkpoint is unavailable")
            self.profile = profile
            if self.perception is not None:
                self.perception.profile = profile
            self.observation = self.last_decision = None
            self.log("positioning", f"Placement mode: {mode}; inputs remain disarmed",
                     checkpoint=profile.placement_checkpoint)
            return profile

    def sync_deck(self):
        with self.lock:
            return self.update_deck(self.detected_deck())

    def update_deck(self, deck):
        self.stop("Deck changed; automatic play paused")
        with self.lock:
            if not self.profile or not self.profile_dir:
                raise ValueError("Load a calibration profile before setting the deck")
            profile = self.profile.with_deck(deck)
            if self.model and self.model_family in BOARD_FAMILIES:
                self.model.validate_profile(profile)
            elif self.model and profile.deck != list(DECK):
                raise ValueError("Select an all-deck checkpoint before changing the Hog-only deck")
            perception = BoardPerception(profile, self.profile_dir)
            atomic_json(self.profile_dir / "profile.json", profile.model_dump())
            self.profile, self.perception = profile, perception
            self.observation = self.last_decision = self.result_reader = None
            self.history = History(enemy_known=False)
            self.last_error = None
            self.state = "ready"
            self.log("deck", "Deck saved; inputs remain off: " + ", ".join(profile.deck))
            return profile

    def load_model(self, reference):
        self.stop("Checkpoint changed; disarmed")
        policy_settings = read_json(WORKSPACE / "policy-settings.json", {})
        if (policy_settings.get("experimental_board_models") is False
                and reference.startswith(("combined/", "competitive/"))):
            raise ValueError("Board/combined policies are disabled by the Ultimate Champion rollback")
        if reference.startswith("combined/"):
            from royale.combined_policy import CombinedPolicy
            model = CombinedPolicy(reference)
            if self.profile:
                model.validate_profile(self.profile)
            checkpoint, family = {"run_id": model.run_id}, "combined"
        elif reference.startswith("competitive/"):
            from royale.competitive_policy import BoardLivePolicy
            model = BoardLivePolicy(reference[len("competitive/"):])
            if self.profile:
                model.validate_profile(self.profile)
            checkpoint, family = {"run_id": model.run_id}, "competitive"
        elif reference.startswith("all/"):
            from royale.live_policy import AllDeckPreview
            model = AllDeckPreview(reference[4:])
            if self.profile:
                model.validate_profile(self.profile)
            checkpoint = {"run_id": model.run_id}
            family = "all"
        else:
            if self.profile and self.profile.deck != list(DECK):
                raise ValueError("This checkpoint only supports Hog Cycle. Select an all-deck checkpoint.")
            model, checkpoint = load_checkpoint(reference, "cpu")
            family = "baseline"
        for p in model.parameters():
            p.requires_grad_(False)
        with self.lock:
            self.model, self.checkpoint, self.model_family = model, reference, family
        self.log("model", f"Loaded frozen research policy {reference}")
        return checkpoint["run_id"]

    def start(self, *, reset_perception=True):
        with self.lock:
            if not self.model or not self.profile or (not self.frame and not self.adapter.serial):
                raise ValueError("Connect MuMu, calibrate and load a compatible checkpoint first")
            if self.model_family in BOARD_FAMILIES:
                self.model.validate_profile(self.profile)
            elif self.profile.deck != list(DECK):
                raise ValueError("Profile deck does not match baseline checkpoint")
            self.armed = False
            self.experimental_inputs = False
            self.arm_request = None
            self.running = True
            self.state = "dry_run"
            self.pending = None
            self.generation += 1
            self.last_error = None
            self.match_result = self.result_candidate = None
            self.result_attempts = 0
            self.result_watch_started = None
            self.session_confirmed_base = self.confirmed
            self.input_faults = []
            self.history = History(enemy_known=False)
            self.latency = Latency()
            self.decision_timing = DecisionTiming()
            self.hand_ready_watch = None
            if self.model_family in ("competitive", "combined"):
                self.model.reset()
            if self.perception and reset_perception:
                self.perception.reset()
            self.started = time.monotonic()
            self.session_id = identifier("session")
            from royale.placement_experiments import SOURCES, profile_fingerprint
            placement_predictor = getattr(self.model, "placement_predictor", None)
            replay_digest = None
            if self.model_family == "all" and isinstance(self.checkpoint, str):
                from royale.multideck_learning import checkpoint_path
                replay_path = checkpoint_path(self.checkpoint.removeprefix("all/"))
                if replay_path.is_file():
                    replay_digest = sha256(replay_path)
            atomic_json(WORKSPACE / "sessions" / self.session_id / "session.json",
                        {"id": self.session_id, "started_at": utc(), "model": self.checkpoint,
                         "profile": self.profile_dir.name, "outcome": None,
                         "placement_profile_sha256": profile_fingerprint(self.profile),
                         "replay_checkpoint_sha256": replay_digest,
                         "placement_checkpoint_sha256": getattr(placement_predictor, "digest", None),
                         "decision_settings": {name: getattr(self.profile, name, None) for name in (
                             "policy_strategy", "defense_strategy", "tactical_strategy", "tower_priority",
                             "model_advice_weight", "model_advice_min_probability", "tower_finish_strategy",
                             "positioning_strategy", "ranged_min_clearance", "ranged_deploy_seconds",
                             "placement_mode", "placement_checkpoint", "placement_max_entropy")},
                         "source_files_at_start_sha256": {name: sha256(Path(__file__).with_name(name))
                                                         for name in SOURCES},
                         "combination": self.model.metadata if self.model_family == "combined" else None,
                         "authorization": None, "experience_status": "quarantined"})
            self.log("session", "Dry-run started. Proposals never change confirmed action history.")
        return self.status()

    def _runtime_problem(self, max_age=.5):
        if not self.model or not self.profile or not self.frame or not self.observation:
            return "Model, profile or observation missing"
        if self.adapter.serial != self.profile.serial:
            return "Selected MuMu instance does not match calibration"
        if self.frame.image.shape[:2] != (self.profile.height, self.profile.width):
            return "Frame resolution does not match calibration"
        if time.monotonic() - self.frame.captured > max_age:
            return "Frame is stale"
        obs = self.observation
        if obs.get("frame_id", self.frame.id) != self.frame.id:
            return "Frame and perception are not aligned"
        if not obs.get("battle"):
            from royale.practice import screen_notice
            return screen_notice(obs.get("screen"))
        if obs.get("deck_mismatch"):
            return obs.get("reason") or "Deck recognition is uncertain"
        hand = obs.get("hand", [])
        learned = obs.get("hand_source") == "learned_embedding"
        if ((not learned and (not obs.get("valid") or not critical_ready(obs)))
                or (learned and (not obs.get("hand_accepted") or not battle_ready(obs))) or len(hand) != 4
                or len(set(hand)) != 4 or any(card not in self.profile.deck for card in hand)):
            return "Hand recognition is uncertain"
        elixir = obs.get("elixir")
        if (not isinstance(elixir, (int, float)) or not math.isfinite(elixir) or not 0 <= elixir <= 10
                or learned and not obs.get("elixir_verified")):
            return "Elixir is unknown"
        if not obs.get("valid"):
            return "Perception is uncertain"
        return None

    def _perception_grace(self):
        obs = self.observation or {}
        return bool(obs.get("hand_source") == "learned_embedding"
                    and battle_ready(obs)
                    and self.frame and time.monotonic() - self.frame.captured <= .5
                    and self.last_trusted_capture is not None
                    and self.frame.captured - self.last_trusted_capture <= 1.)

    def _transition_grace(self):
        obs = self.observation or {}
        return bool(self.profile and self.profile.vision_backend == "learned"
                    and obs.get("battle_transition") and not obs.get("battle")
                    and self.frame and obs.get("frame_id") == self.frame.id
                    and 0 <= time.monotonic() - self.frame.captured <= .5
                    and self.last_trusted_capture is not None
                    and 0 <= time.monotonic() - self.last_trusted_capture <= 3.)

    def _freshness_grace(self):
        obs = self.observation or {}
        if not obs.get("battle"):
            return False
        # An in-flight action already forbids further dispatch. Keep observing its
        # animation until the confirmation deadline; stale frames never count as evidence.
        if self.pending and time.monotonic() - self.pending["time"] <= CONFIRMATION_TIMEOUT + .5:
            return True
        return bool(obs.get("valid") and critical_ready(obs)
                    and self.last_trusted_capture is not None
                    and time.monotonic() - self.last_trusted_capture <= FRESH_FRAME_GRACE)

    def _mask(self, obs):
        if self.model_family in BOARD_FAMILIES:
            from royale.live_policy import visible_mask
            return visible_mask(obs, self.profile)
        mask = legal_mask(obs["hand"], obs["elixir"], obs["confidence"], obs["battle"])
        # The Log is a home-side spell, unlike Fireball.
        offset = 1 + DECK.index("the-log") * 576
        mask[offset:offset + 18 * 18] = False
        return mask

    def request_autoplay(self, authorization, timeout=30):
        with self.lock:
            if not authorization or len(authorization.strip()) < 20:
                raise ValueError("Describe the environment and permission authorizing automation")
            if self.state != "dry_run" or not self.running:
                raise ValueError("Start a dry run before requesting autoplay")
            if not self.profile or not self.profile.geometry_reviewed:
                raise ValueError("Review calibration before requesting autoplay")
            self.arm_request = {"authorization": authorization, "generation": self.generation,
                                "deadline": time.monotonic() + timeout}
            self.log("control", "Autoplay requested; waiting for a fresh recognized battle")

    def enable_autoplay(self, authorization):
        """Remember permission for this target; only the capture worker may auto-arm."""
        with self.lock:
            if not authorization or len(authorization.strip()) < 20:
                raise ValueError("Describe the environment and permission authorizing automation")
            if (not self.model or not self.profile or not self.profile.geometry_reviewed
                    or self.adapter.serial != self.profile.serial):
                raise ValueError("Connect MuMu and load a compatible model and reviewed profile first")
            if self.model_family in BOARD_FAMILIES:
                self.model.validate_profile(self.profile)
            selected = getattr(self.adapter, "instance", None)
            self.autoplay_authorization = authorization
            self.autoplay_target = (self.adapter.serial, selected["index"] if selected else None)
            self.autoplay_paused = False
            self.autoplay_pause_reason = None
            self.play_again_candidate = None
            if not self.running:
                self.state, self.last_error = "watching", None
            self.log("control", "Automatic autoplay enabled; waiting for a recognized valid battle")

    def _autoplay_when_ready(self):
        with self.lock:
            if (not self.autoplay_authorization or self.autoplay_paused or self.armed
                    or self.pending or self.arm_request or self.shutdown.is_set()
                    or self.gesture_process is not None
                    or not self.autoplay_available()):
                return
            selected = getattr(self.adapter, "instance", None)
            target = (self.adapter.serial, selected["index"] if selected else None)
            if target != self.autoplay_target or self._runtime_problem() is not None:
                return
            if not self.running:
                # This fresh frame is already recognized. Resetting its temporal
                # evidence makes the next overtime card animation look nonbattle.
                # Perception resets itself on actual nonbattle transitions.
                self.start(reset_perception=False)
            # Keep the normal arming and dispatch checks, including the 500 ms limit.
            try:
                self.arm(self.autoplay_authorization, experimental=True)
            except ValueError as exc:
                # Starting a session can age a previously fresh frame past the input gate.
                if not (self._recoverable_observation_problem(str(exc))
                        and self._wait_for_observation(str(exc))):
                    raise

    def _play_again_ready(self):
        frame, obs = self.frame, self.observation
        return bool(self._continuous_autoplay() and self.autoplay_available()
                    and not self.shutdown.is_set() and self.model
                    and self.profile.geometry_reviewed and frame and obs
                    and not self.armed and self.gesture_process is None and not self.arm_request
                    and not obs.get("battle") and not obs.get("battle_transition")
                    and obs.get("screen") not in ("lobby", "practice_menu", "training_confirm")
                    and obs.get("frame_id") == frame.id
                    and 0 <= time.monotonic() - frame.captured <= .5)

    def _play_again_when_ready(self):
        with self.lock:
            # Only an actual fresh battle releases the one-tap latch. Stop/Start
            # and a loading/unknown screen must not retry the same rematch button.
            if (self._runtime_problem() is None
                    and self.observation.get("frame_id") == self.frame.id
                    and 0 <= time.monotonic() - self.frame.captured <= .5):
                self.play_again_clicked = False
                self.play_again_candidate = None
                return
            if not self._play_again_ready():
                self.play_again_candidate = None
                return
            now = time.monotonic()
            if self.play_again_clicked or now - self.last_play_again_check < .75:
                return
            self.last_play_again_check = now
            frame, observation, profile = self.frame, self.observation, self.profile
            generation = self.generation
        try:
            if self.play_again_reader is None:
                from royale.outcomes import PlayAgainReader
                self.play_again_reader = PlayAgainReader()
            reading = self.play_again_reader.read(frame.image)
            if (reading is None and self.match_result and self.result_reader is not None
                    and self.match_result.get("terminal_button") == "play_again"):
                verified = self.result_reader.read(frame.image)
                if verified and verified.get("outcome") == self.match_result.get("outcome"):
                    reading = (verified.get("evidence") or {}).get("terminal_button")
        except Exception as exc:
            with self.lock:
                self.play_again_candidate = None
                if self.play_again_error is None:
                    self.log("navigation", f"Play Again detection unavailable; no tap: {exc}")
                self.play_again_error = str(exc)
            return
        with self.lock:
            if (generation != self.generation or frame is not self.frame
                    or observation is not self.observation or profile is not self.profile
                    or not self._play_again_ready()):
                self.play_again_candidate = None
                return
            self.play_again_error = None
            previous = self.play_again_candidate
            self.play_again_candidate = ({"reading": reading, "frame": frame.id, "captured": frame.captured}
                                         if reading else None)
            if (not reading or not previous or frame.id <= previous["frame"]
                    or not 0 < frame.captured - previous["captured"] <= 3
                    or abs(reading["target"][0] - previous["reading"]["target"][0]) > .025 * profile.width
                    or abs(reading["target"][1] - previous["reading"]["target"][1]) > .025 * profile.height):
                return
            target = tuple(reading["target"])
            # Two corroborated result frames resolve a pending battle transition,
            # but never count its last card gesture as a confirmed play.
            self.stop("Match finished; autoplay selecting Play Again", pause_autoplay=False)
            if not self._play_again_ready():
                return
            if self.match_result is None:
                self.record_observation(frame, observation, "result_unverified")
            generation = self.generation
            self.play_again_clicked = True
            try:
                process = self.adapter.dispatch_tap(target)
            except OSError as exc:
                self.fault(f"Play Again input failed; no retry: {exc}")
                return
            self.gesture_process = process
            self.state = "watching"
            self.last_decision = {"action_id": 0, "action": "PLAY AGAIN", "card": None, "tile": None,
                                  "state": "dispatched", "frame_id": frame.id,
                                  "reason": "Play Again selected; waiting for the next battle"}
            # Reuse the one-in-flight input worker, without treating a menu tap
            # as card latency or a confirmed gameplay action.
            self.gesture_thread = threading.Thread(target=self._finish_gesture,
                                                   args=(process, generation, None, True),
                                                   daemon=True, name="mumu-play-again")
            self.gesture_thread.start()
            self.log("navigation", "Play Again tapped; waiting for the next battle",
                     target=list(target), frame_ids=[previous["frame"], frame.id], evidence=reading)

    def _arm_when_ready(self):
        with self.lock:
            request = self.arm_request
            if not request:
                return
            if request["generation"] != self.generation or time.monotonic() > request["deadline"]:
                self.arm_request = None
                self.log("control", "Pending autoplay expired or cancelled; inputs remain off")
            elif self._runtime_problem() is None:
                try:
                    self.arm(request["authorization"], experimental=True)
                except ValueError as exc:
                    if not self._recoverable_observation_problem(str(exc)):
                        raise

    def arm(self, authorization, *, experimental=False):
        with self.lock:
            if not authorization or len(authorization.strip()) < 20:
                raise ValueError("Describe the environment and permission authorizing automation")
            if self.state != "dry_run" or not self.running:
                raise ValueError("Start and inspect a dry run before arming")
            if self.model_family in BOARD_FAMILIES and not experimental:
                raise ValueError("All-deck preview cannot dispatch: board-aware live policy validation is incomplete")
            if not self.profile or not self.profile.geometry_reviewed:
                raise ValueError("Review the arena and hand calibration before enabling inputs")
            if not experimental:
                validation = read_json(self.profile_dir / "validation.json", {})
                if not validation.get("passed"):
                    raise ValueError("Arming blocked: real held-out vision validation is required")
                if (validation.get("profile_sha256") != sha256(self.profile_dir / "profile.json")
                        or validation.get("template_hashes") !=
                        {p.name: sha256(p) for p in self.profile_dir.glob("*.png")}):
                    raise ValueError("Vision profile changed since validation; rerun the held-out benchmark")
            problem = self._runtime_problem()
            if problem:
                raise ValueError(problem)
            if self.model_family in BOARD_FAMILIES:
                self.model.validate_profile(self.profile)
            elif self.profile.deck != list(DECK):
                raise ValueError("Checkpoint deck does not match calibration")
            self.armed = True
            self.arm_request = None
            self.experimental_inputs = experimental
            self.record_frames = experimental
            self.last_trusted_capture = self.frame.captured
            self.state = "armed"
            self.log("authorization", authorization, input_mode="experimental_autoplay" if experimental else "validated")
            session_path = WORKSPACE / "sessions" / self.session_id / "session.json"
            session = read_json(session_path)
            session["authorization"] = authorization
            session["input_mode"] = "experimental_autoplay" if experimental else "validated"
            session["perception_validated"] = not experimental
            session["model_validated"] = False
            session.setdefault("first_arm_elapsed", (self.observation.get("clock") or {}).get("elapsed"))
            atomic_json(session_path, session)
        return self.status()

    def step(self):
        with self.lock:
            if not self.model or not self.frame or not self.observation:
                raise ValueError("No compatible model or calibrated observation")
            if self.pending or self.gesture_process is not None:
                return self.last_decision
            frame, obs, generation = self.frame, copy.deepcopy(self.observation), self.generation
            obs["decision_timing"] = self.decision_timing.context(frame.captured)
            model, profile, family = self.model, self.profile, self.model_family
            max_age = 2.0 if self.model_family in BOARD_FAMILIES and not self.armed else .5
            problem = self._runtime_problem(max_age)
            if problem:
                self.rejected += 1
                transient = ((problem in ("Hand recognition is uncertain", "Elixir is unknown")
                              and self._perception_grace())
                             or (problem == "Battle screen not recognized" and self._transition_grace())
                             or (problem == "Frame is stale" and self._freshness_grace()))
                if self.armed and not transient:
                    if not (self._recoverable_observation_problem(problem)
                            and self._wait_for_observation(problem)):
                        self.fault(problem)
                self.last_decision = {"action_id": 0, "action": "WAIT", "card": None, "tile": None,
                                      "state": "blocked", "reason": problem,
                                      "frame_id": frame.id}
                return self.last_decision
            features = self.history.features(time.monotonic() - self.started, clock_known=False)
            obs["captured"] = frame.captured
            obs["input_delay_seconds"] = max(
                CARD_DRAG_SECONDS, min(1., self.latency.recent_median(
                    "card_input_ms", CARD_DRAG_SECONDS * 1000) / 1000))
        inference_started = time.perf_counter()
        if family in BOARD_FAMILIES:
            decision = model.predict(obs, profile)
        else:
            with torch.inference_mode():
                logits, _ = model(torch.from_numpy(features).unsqueeze(0))
                mask = self._mask(obs)
                scores = logits[0].numpy().copy()
                scores[~mask] = -np.inf
                chosen = int(choose_actions(torch.from_numpy(scores).unsqueeze(0),
                                           getattr(model, "decision_rule", "play-mass-v1")
                                           == "play-mass-v1")[0])
                top = np.argsort(scores)[-5:][::-1]
            decision = {"action_id": chosen, "action": action_label(chosen),
                        "candidates": [{"action": action_label(int(i)), "score": float(scores[i])}
                                       for i in top if np.isfinite(scores[i])]}
        inference_ms = (time.perf_counter() - inference_started) * 1000
        self.latency.add("inference_ms", inference_ms)
        decision.update(id=identifier("decision"), frame_id=frame.id, time=utc(), state="proposed",
                        inference_ms=inference_ms)
        chosen = decision.get("action_id")
        with self.lock:
            self.last_decision = decision
            if (generation != self.generation or self.model is not model or self.profile is not profile
                    or not self.running or not self.armed or chosen == 0):
                decision["state"] = "wait" if chosen == 0 else "dry_run"
                self.log("decision", decision["action"], decision=decision)
                return decision
            if self.pending:
                decision["state"] = "skipped_inflight"
                return decision
            fresh, current = self.frame, self.observation
            problem = self._runtime_problem()
            if problem == "Frame is stale" and fresh.id == frame.id and self._freshness_grace():
                self.rejected += 1
                decision.update(state="blocked", reason="Frame became stale during inference; waiting")
                return decision
            if problem or fresh.id != frame.id:
                if not ((problem is None or self._recoverable_observation_problem(problem))
                        and self._wait_for_observation(problem or "New frame arrived; recomputing next action")):
                    self.fault("State changed before dispatch")
                decision.update(state="blocked", reason="State changed before dispatch")
                return decision
            mask = self._mask(current)
            if type(chosen) is not int or not 0 <= chosen < len(mask):
                self.fault("Invalid model action")
                decision.update(state="blocked", reason="Invalid model action")
                return decision
            if not mask[chosen] or self.last_dispatch_frame == fresh.id:
                self.fault("State changed before dispatch")
                decision.update(state="blocked", reason="State changed before dispatch")
                return decision
            is_ability = family in BOARD_FAMILIES and chosen == 1
            if is_ability:
                identity, tile = profile.ability_card, None
                ability = current.get("ability") or {}
                if (not identity or not profile.ability_region or ability.get("card") != identity
                        or not ability.get("active_unit_observed") or not ability.get("ready")):
                    self.fault("Ability is not verified ready")
                    return decision
                x, y, w, h = profile.ability_region
                target = (x + w // 2, y + h // 2)
                cost = profile.ability_cost
                start = None
            else:
                if family in BOARD_FAMILIES:
                    from royale.live_policy import decode
                    identity, tile = decode(chosen, sorted(profile.deck))
                else:
                    card, x, y = decode_action(chosen)
                    identity, tile = DECK[card], (x, y)
                if decision.get("card", identity) != identity or decision.get("tile", list(tile)) != list(tile):
                    self.fault("Model action identity mismatch")
                    return decision
                if (family in BOARD_FAMILIES
                        and getattr(profile, "positioning_strategy", "legacy") == "threat_aware"):
                    from royale.positioning import RANGED, ranged_placement_check
                    if base_card(identity) in RANGED:
                        timed = with_live_timing({**current, "captured": fresh.captured,
                                                 "input_delay_seconds": obs["input_delay_seconds"]})
                        safety = ranged_placement_check(identity, list(tile), timed, profile)
                        decision["dispatch_placement_safety"] = safety
                        if not safety["allowed"]:
                            self.rejected += 1
                            decision.update(state="blocked", execution_permitted=False,
                                            reason="Unsafe ranged placement blocked before input: " + safety["reason"])
                            self.log("positioning", decision["reason"], decision=decision)
                            self.record_observation(fresh, current, "positioning_rejected", decision)
                            return decision
                slot = current["hand"].index(identity)
                start = profile.slot_center(slot)
                target = profile.target(*tile)
                details = play_details(current, profile, identity)
                if details is None:
                    self.fault("Card cost or copied card is not verified")
                    return decision
                cost = details[0]
            if not (0 <= target[0] < profile.width and 0 <= target[1] < profile.height):
                self.fault("Calibrated target is outside frame")
                return decision
            if time.monotonic() - fresh.captured > .5:
                decision.update(state="blocked", reason="Frame became stale before input; waiting")
                if not self._freshness_grace():
                    if not self._wait_for_observation("Frame became stale before input; waiting"):
                        self.fault("Frame stale before input; disarmed")
                return decision
            # Only this locked section may spawn a touch command. Stop increments generation under the same lock.
            dispatched_at = time.monotonic()
            process = self.adapter.dispatch_tap(target) if is_ability else self.adapter.dispatch(start, target)
            self.gesture_process = process
            self.latency.add("capture_to_dispatch_ms", (time.monotonic() - fresh.captured) * 1000)
            self.last_dispatch_frame = fresh.id
            self.pending = {"decision": decision, "card_key": identity, "cost": cost,
                            "kind": "ability" if is_ability else "play", "time": time.monotonic(),
                            "hand": list(current["hand"]), "elixir": current["elixir"],
                            "slot": None if is_ability else slot,
                            "frame_id": frame.id, "tile": list(tile) if tile else None,
                            "evidence_frames": 0, "resource_seen": False,
                            "required_frames": 2 if self.experimental_inputs or is_ability
                            or current.get("hand_source") == "learned_embedding" else 1,
                            "last_checked_frame": frame.id, "last_checked_capture": fresh.captured}
            decision.update(state="dispatched_unconfirmed", execution_permitted=True,
                            target=list(target), input_mode="experimental_autoplay" if self.experimental_inputs else "validated")
            if "placement_trace" in decision:
                decision["placement_trace"].update(
                    dispatched_card=identity, dispatched_tile=list(tile) if tile else None,
                    dispatch_frame_id=fresh.id, landing_position_verified=False)
            self.state = "playing"
            try:
                self.log("execution", "Gesture dispatched; awaiting visible confirmation", decision=decision)
                self.record_observation(frame, obs, "before", decision)
            except Exception:
                # A failed audit write must not strand an already-dispatched child process.
                self.gesture_thread = threading.Thread(target=self._finish_gesture,
                                                       args=(process, generation, dispatched_at, is_ability),
                                                       daemon=True, name="mumu-gesture-result")
                self.gesture_thread.start()
                self.fault("Execution evidence could not be recorded; no retry")
                raise
        if threading.current_thread() is self.thread:
            # Capture continues during ADB's gesture wait; no second action can overlap.
            self.gesture_thread = threading.Thread(target=self._finish_gesture,
                                                   args=(process, generation, dispatched_at, is_ability),
                                                   daemon=True, name="mumu-gesture-result")
            self.gesture_thread.start()
        else:
            self._finish_gesture(process, generation, dispatched_at, is_ability)
        return decision

    def _finish_gesture(self, process, generation, dispatched_at=None, is_ability=False):
        started = time.perf_counter()

        def fail(reason):
            with self.lock:
                if generation == self.generation:
                    if not self._hold_pending(reason):
                        self.fault(reason)

        try:
            process.communicate(timeout=2)
            if process.returncode:
                fail("ADB gesture failed; no retry")
            elif dispatched_at is not None and not is_ability:
                with self.lock:
                    if generation == self.generation:
                        self.latency.add("card_input_ms", (time.monotonic() - dispatched_at) * 1000)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            fail("ADB gesture timed out; no retry")
        except OSError as exc:
            fail(f"ADB gesture transport failed; no retry: {exc}")
        finally:
            self.latency.add("gesture_transport_ms", (time.perf_counter() - started) * 1000)
            with self.lock:
                if self.gesture_process is process:
                    self.gesture_process = None

    def confirm(self):
        with self.lock:
            if not self.pending:
                return
            p, obs = self.pending, self.observation
            now, frame = time.monotonic(), self.frame
            deadline = p["time"] + CONFIRMATION_TIMEOUT
            continuous = self._continuous_autoplay()
            resynced = False
            issue = None
            if not obs or not frame:
                issue = "observation missing"
            elif obs.get("frame_id", frame.id) != frame.id:
                issue = "frame and perception are not aligned"
            elif not 0 <= now - frame.captured <= .5:
                issue = "frame is stale or has a future timestamp"
            elif frame.captured <= p["time"]:
                issue = "frame predates dispatch"
            elif frame.captured > deadline and not continuous:
                issue = "frame arrived after the confirmation deadline"
            elif not obs.get("battle"):
                if (obs.get("screen") in ("result", "lobby", "practice_menu", "training_confirm")
                        and self._wait_for_observation("Match ended while awaiting action evidence")):
                    return
                issue = "battle not recognized"
            elif frame.id > p["last_checked_frame"] and frame.captured > p["last_checked_capture"]:
                p.update(last_checked_frame=frame.id, last_checked_capture=frame.captured,
                         last_frame_issue=None)
                if obs.get("deck_mismatch"):
                    reason = obs.get("reason") or "Deck reading uncertain; press d to review the configured deck"
                    if not self._hold_pending(reason):
                        p["decision"].update(state="unconfirmed", reason=reason)
                        self.record_observation(frame, obs, "after", p["decision"])
                        self.fault(reason)
                        return
                    # A noisy card identity must not erase independently verified
                    # spending or slot evidence for the already-dispatched action.
                source = action_confirmation.observe(p, obs, self.profile.deck)
                if source:
                    p["confirmation_source"] = source
                    p["confirmed_observation"] = copy.deepcopy(obs)
                # A completed drag that left the same verified hand for three
                # post-timeout frames did not consume the card. Replan, never replay
                # the stored gesture or enter a hypothetical action into history.
                unchanged = (continuous and frame.captured > deadline and p["kind"] == "play"
                             and self.gesture_process is None and not p["resource_seen"]
                             and obs.get("hand") == p["hand"] and self._runtime_problem() is None)
                if unchanged:
                    p.setdefault("unchanged_since", frame.captured)
                    p["unchanged_frames"] = p.get("unchanged_frames", 0) + 1
                else:
                    p.pop("unchanged_since", None)
                    p["unchanged_frames"] = 0
                resynced = action_confirmation.observe_resync(
                    p, obs, frame.id, frame.captured,
                    eligible=(continuous and frame.captured - p["time"] >= CONFIRMATION_RESYNC_AFTER
                              and self.gesture_process is None and self._runtime_problem() is None))
                p["decision"]["confirmation"] = action_confirmation.evidence(p)
                self.record_observation(frame, obs, "after", p["decision"])
            if issue:
                p["last_frame_issue"] = issue
                p.pop("resync", None)

            # Consume in-window evidence before expiring, even if its processing
            # crosses the deadline. ADB success alone still cannot confirm a play.
            if p.get("confirmation_source") and self.gesture_process is None:
                confirmed_obs = p["confirmed_observation"]
                if self.model_family == "baseline" and p["kind"] == "play":
                    self.history.own.append((now - self.started, DECK.index(p["card_key"])))
                if self.perception and p["tile"] is not None:
                    self.perception.memory.confirm_position(p["card_key"], p["tile"], confirmed_obs)
                    if obs is not None:
                        enemy = [e for e in obs.get("events", []) if e.get("side") == "enemy"]
                        obs["events"] = sorted([dict(e) for e in self.perception.memory.events] + enemy,
                                              key=lambda e: e.get("time") or 0)[-64:]
                self.confirmed += 1
                self.latency.add("confirmation_ms", (now - p["time"]) * 1000)
                stages = {}
                for key in ("resource", "slot_departure", "replacement"):
                    stamp = p.get(f"first_{key}_capture")
                    if isinstance(stamp, (int, float)) and stamp >= p["time"]:
                        stages[key + "_ms"] = (stamp - p["time"]) * 1000
                        self.latency.add("confirmation_" + key + "_ms", stages[key + "_ms"])
                p["decision"]["confirmation_stages"] = stages
                if not confirmed_obs.get("valid"):
                    self.hand_ready_watch = {"dispatched_at": p["time"]}
                else:
                    self.latency.add("post_action_hand_ready_ms", (now - p["time"]) * 1000)
                p["decision"]["state"] = "confirmed"
                if p.get("recovering"):
                    if p.get("original_reason") is None:
                        p["decision"].pop("reason", None)
                    else:
                        p["decision"]["reason"] = p["original_reason"]
                self.log("confirmation", "Visible action confirmed", decision=p["decision"])
                self.pending = None
                if p.get("recovering"):
                    self.state, self.last_error = "dry_run", None
            elif (continuous and p.get("unchanged_frames", 0) >= 3
                  and p["last_checked_capture"] - p["unchanged_since"] >= .5):
                reason = "Card remained in hand after timeout; automatically replanning"
                p["decision"].update(state="not_applied", reason=reason)
                self.rejected += 1
                self.log("confirmation", reason, decision=p["decision"])
                self.pending = None
                self.armed = self.experimental_inputs = False
                self.state, self.last_error = "dry_run", None
            elif resynced and not p.get("confirmation_source"):
                # Missed spending/cycle evidence must not block the rest of the match.
                # Retire the unresolved action, without confirming it or replaying its gesture.
                evidence = p["resync"]
                reason = "Confirmation incomplete; autoplay replanning from stable current hand and elixir"
                p["decision"].update(
                    state="unconfirmed", reason=reason,
                    recovery={"source": "fresh_current_state", "frame_ids": evidence["frame_ids"],
                              "stable_seconds": evidence["last_capture"] - evidence["since"],
                              "action_confirmed": False})
                self.rejected += 1
                self.log("confirmation", reason, decision=p["decision"])
                self.record_observation(frame, obs, "confirmation_resync", p["decision"])
                self.pending = None
                self.armed = self.experimental_inputs = False
                self.state, self.last_error = "dry_run", None
            elif now > deadline:
                if self._hold_pending("Confirmation delayed: " + action_confirmation.missing(p)):
                    return
                reason = "Action confirmation timed out; no retry: " + action_confirmation.missing(p)
                p["decision"].update(state="unconfirmed", reason=reason,
                                     confirmation=action_confirmation.evidence(p))
                self.log("confirmation", reason, decision=p["decision"])
                self.fault(reason)

    def status(self):
        with self.lock:
            return {"state": self.state, "armed": self.armed, "running": self.running,
                    "decision_timing": self.decision_timing.summary(),
                    "input_mode": "experimental_autoplay" if self.armed and self.experimental_inputs else
                    "validated" if self.armed else "off",
                    "autoplay_pending": self.arm_request is not None,
                    "confirmation_pending": self.pending is not None,
                    "confirmation_recovering": bool(self.pending and self.pending.get("recovering")),
                    "automatic_autoplay": self.autoplay_authorization is not None,
                    "autoplay_active": bool(self.autoplay_authorization and not self.autoplay_paused),
                    "autoplay_paused": self.autoplay_paused,
                    "autoplay_pause_reason": self.autoplay_pause_reason,
                    "input_faults": copy.deepcopy(self.input_faults),
                    "match_result": self.match_result,
                    "instance": getattr(self.adapter, "instance", None),
                    "serial": self.adapter.serial, "frame_id": self.frame.id if self.frame else None,
                    "capture_backend": getattr(self.adapter, "capture_backend", None),
                    "frame_age_ms": round((time.monotonic() - self.frame.captured) * 1000)
                    if self.frame else None, "captures": self.captures, "confirmed": self.confirmed,
                    "rejected": self.rejected, "observation": self.observation,
                    "latency": self.latency.report(),
                    "profile": self.profile_dir.name if self.profile_dir else None,
                    "checkpoint": self.checkpoint, "decision": self.last_decision,
                    "model_family": self.model_family,
                    "session_id": self.session_id, "error": self.last_error,
                    "input_gate": "Automatic play waiting for action evidence; recovery active"
                    if self.pending and self.pending.get("recovering")
                    else "Experimental autoplay enabled; runtime checks active" if self.armed and self.experimental_inputs
                    else "Automatic play paused; Space resumes" if self.autoplay_authorization and self.autoplay_paused
                    else "Automatic play waiting for a fresh recognized valid battle" if self.autoplay_authorization
                    else "Space starts autoplay in a permitted test battle; Esc stops" if self.model_family in BOARD_FAMILIES
                    else "Real held-out vision validation required"}
