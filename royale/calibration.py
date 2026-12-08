"""One-time native frozen-frame calibration. The main application stays in the terminal."""
from __future__ import annotations

import cv2

from royale import store
from royale.contracts import DECK
from royale.emulator import ADB
from royale.sources import Cancelled, check_cancel
from royale.vision import Profile, save_templates

STEPS = (
    "Arena: top-left", "Arena: top-right", "Arena: bottom-right", "Arena: bottom-left",
    "Slot 1: top-left", "Slot 1: bottom-right",
    "Slot 2: top-left", "Slot 2: bottom-right",
    "Slot 3: top-left", "Slot 3: bottom-right",
    "Slot 4: top-left", "Slot 4: bottom-right",
    "Battle anchor: top-left", "Battle anchor: bottom-right",
    "Elixir fill: top-left", "Elixir fill: bottom-right",
)


def profile_from_points(points, width, height, serial, cards, profile_data=None):
    if len(points) != 16:
        raise ValueError("Select all 16 calibration points")
    def region(index):
        a, b = points[index:index + 2]
        return min(a[0], b[0]), min(a[1], b[1]), abs(b[0] - a[0]), abs(b[1] - a[1])
    settings = dict(profile_data or {})
    settings.update(name=f"MuMu {width}x{height}", serial=serial, width=width, height=height,
                    arena=points[:4], slots=[region(i) for i in (4, 6, 8, 10)],
                    anchor=region(12), elixir=region(14), cards=cards, geometry_reviewed=True)
    return Profile(**settings)


def calibrate(serial, cards, progress=lambda **kw: None, cancel=None, adapter=None, profile_data=None):
    deck = profile_data.get("deck", list(DECK)) if profile_data else list(DECK)
    if len(cards) != 4 or len(set(cards)) != 4 or any(c not in deck for c in cards):
        raise ValueError("Supply four distinct visible card IDs from the configured deck, left to right")
    adb = adapter or ADB()
    adb.connect(serial)
    frame = adb.capture()
    height, width = frame.shape[:2]
    scale = min(1., 900 / height, 700 / width)
    display = cv2.resize(frame, (round(width * scale), round(height * scale)))
    points = []
    window = "Oracle calibration | click | R reset | Enter save | Esc cancel"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

    def click(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < len(STEPS) and y >= 42:
            px, py = round(x / scale), round((y - 42) / scale)
            if 0 <= px < width and 0 <= py < height:
                points.append((px, py))

    cv2.setMouseCallback(window, click)
    try:
        while True:
            check_cancel(cancel)
            visible = cv2.copyMakeBorder(display.copy(), 42, 0, 0, 0, cv2.BORDER_CONSTANT,
                                        value=(25, 25, 25))
            label = f"{len(points) + 1}/16 {STEPS[len(points)]}" if len(points) < 16 else "Review mapping. Enter saves; R resets."
            cv2.putText(visible, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, .48, (220, 220, 220), 1)
            for i, (x, y) in enumerate(points):
                position = (round(x * scale), round(y * scale) + 42)
                cv2.circle(visible, position, 4, (230, 160, 240), -1)
                cv2.putText(visible, str(i + 1), (position[0] + 5, position[1] - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, .4, (220, 220, 220), 1)
            cv2.imshow(window, visible)
            key = cv2.waitKey(30) & 0xff
            if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                raise Cancelled("Calibration cancelled")
            if key in (ord("r"), ord("R")):
                points.clear()
            if key in (10, 13) and len(points) == 16:
                profile = profile_from_points(points, width, height, adb.serial, cards, profile_data)
                directory = store.WORKSPACE / "profiles" / store.identifier("profile")
                save_templates(frame, profile, directory)
                store.atomic_json(directory / "profile.json", profile.model_dump())
                progress(stage="calibrate", fraction=1, profile_id=directory.name)
                return {"id": directory.name, "input_enabled": False}
    finally:
        cv2.destroyWindow(window)
