"""Explicit one-match Training Camp navigation. Never select trophy matchmaking."""
from __future__ import annotations

import threading
import time
import subprocess

import cv2
import numpy as np

from royale import store
from royale.vision import crop, load_anchors, similarity


def screen_notice(state):
    return {
        "result": "Match finished.",
        "lobby": "Lobby, not a battle.",
        "practice_menu": "Training Camp menu.",
        "training_confirm": "Training Camp confirmation.",
    }.get(state, "Battle screen not recognized")


class PracticeNavigator:
    def __init__(self, directory, profile):
        self.profile = profile
        manifest = store.read_json(directory / "practice-navigation.json", {})
        if manifest.get("scope") != "one_builtin_training_match":
            raise ValueError("Reviewed Training Camp navigation calibration is missing")
        self.buttons = []
        for entry in manifest.get("buttons", []):
            if entry["state"] not in ("training_confirm", "practice_menu", "result", "lobby"):
                raise ValueError("Unsupported practice navigation state")
            x, y, w, h = entry["region"]
            px, py = entry["target"]
            if not (0 <= x < x + w <= profile.width and 0 <= y < y + h <= profile.height
                    and x <= px < x + w and y <= py < y + h):
                raise ValueError("Practice button calibration is outside frame")
            path = store.contained(directory, entry["template"])
            if store.sha256(path) != entry["sha256"]:
                raise ValueError("Practice template integrity mismatch")
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError("Unreadable practice template")
            self.buttons.append((entry, image))
        self.anchors = load_anchors(directory)

    def screen(self, image):
        if image.shape[:2] != (self.profile.height, self.profile.width):
            raise ValueError("Practice navigation resolution mismatch")
        for entry, template in self.buttons:
            region = crop(image, entry["region"])
            delta = np.abs(region.astype(np.float32) - template.astype(np.float32)).mean() / 255
            if delta < .05 and similarity(region, template) >= .99:
                return entry["state"], tuple(entry["target"])
        if max((similarity(crop(image, self.profile.anchor), a) for a in self.anchors), default=0.) >= .99:
            return "battle", None
        return "unknown", None

    def run(self, controller, generation, timeout=30):
        deadline, clicked, changed_at = time.monotonic() + timeout, None, 0.
        while time.monotonic() < deadline:
            with controller.lock:
                if controller.generation != generation:
                    raise ValueError("Practice launch cancelled by STOP")
            started = time.monotonic()
            image = controller.adapter.capture()
            state, target = self.screen(image)
            perception = getattr(controller, "perception", None)
            if state == "unknown" and perception and perception.battle_frame(image, started).get("battle"):
                state, target = "battle", None
            with controller.lock:
                if controller.generation != generation:
                    raise ValueError("Practice launch cancelled by STOP")
                if state == "battle":
                    controller.log("practice", "Battle recognized; navigation finished")
                    return
                if state != "unknown" and state != clicked:
                    if time.monotonic() - started > .5:
                        raise ValueError("Practice frame is stale")
                    process = controller.adapter.dispatch_tap(target)
                    clicked, changed_at = state, time.monotonic()
                    controller.log("practice", f"Selected {state}", target=list(target))
                else:
                    process = None
            if process:
                try:
                    process.communicate(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate()
                    raise ValueError("Practice navigation input timed out; no retry") from None
                if process.returncode:
                    raise ValueError("Practice navigation input failed; no retry")
            elif clicked and time.monotonic() - changed_at > 6:
                raise ValueError("Practice screen did not advance; no retry")
        raise ValueError("No recognized Training Camp screen; no input to unknown screens")


def launch_practice(controller, authorization):
    if not authorization or len(authorization.strip()) < 20:
        raise ValueError("Practice automation requires a scoped operator declaration")
    if not controller.profile or controller.adapter.serial != controller.profile.serial:
        raise ValueError("Load the selected MuMu profile before starting Training Camp")
    controller.stop("Explicit Training Camp launch; disarmed")
    generation = controller.generation
    controller.shutdown.set()
    if controller.thread:
        controller.thread.join(timeout=4)
        if controller.thread.is_alive():
            raise ValueError("Capture has not stopped for practice navigation")
    try:
        PracticeNavigator(controller.profile_dir, controller.profile).run(controller, generation)
    finally:
        # Observation can recover after a cancelled launch; input permission cannot.
        controller.shutdown.clear()
        controller.thread = threading.Thread(target=controller.capture_loop, daemon=True, name="mumu-capture")
        controller.thread.start()
