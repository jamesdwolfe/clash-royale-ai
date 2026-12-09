"""Compact, keyboard-first monitor inspired by the supplied terminal screenshots."""
from __future__ import annotations

import asyncio
from functools import lru_cache
import math
import os
import sys
import time

import cv2
import numpy as np
from rich.color import Color
from rich.console import Group
from rich.style import Style
from rich.text import Text
from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.geometry import Size
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, OptionList, RichLog, Static
from textual.widgets.option_list import Option

from royale.console_service import ConsoleService, HELP, compact_event
from royale.board_preview import board_text, reconstruct
from royale.board_vision import overlay
from royale.deck_detection import DeckDetection
from royale.native_preview import NativePreview
from royale.store import utc

WHITE, DIM, PURPLE, CYAN, GOLD = "#d9dcda", "#7e8788", "#cb83ed", "#92bfc9", "#e5d7a9"


def windows_viewport():
    """Read the visible console rectangle, not buffer size or COLUMNS/LINES."""
    if os.name != "nt":
        return None
    try:
        width, height = os.get_terminal_size(sys.__stdout__.fileno())
    except (OSError, ValueError, AttributeError):
        return None
    return Size(width, height) if width > 0 and height > 0 else None


def elixir_line(label, value, width=24, label_width=12):
    line = Text(f"{label:<{label_width}}", style=WHITE, no_wrap=True, overflow="ellipsis")
    known = isinstance(value, (int, float)) and math.isfinite(value)
    filled = round(max(0, min(10, value)) / 10 * width) if known else 0
    line.append("\u2501" * filled, style=f"bold {PURPLE}")
    line.append("\u2501" * (width - filled), style="#45384e")
    line.append(f"  {value:4.1f} / 10" if known else "  UNKNOWN", style=WHITE if known else DIM)
    return line


def latency_view(status):
    observation = status.get("observation") or {}
    def latency(key):
        value = observation.get(key)
        return f"{value:.0f}" if isinstance(value, (int, float)) else "?"
    return Text(f"CAP {latency('capture_ms')}ms  VISION {latency('perception_ms')}ms",
                style=DIM, no_wrap=True, overflow="ellipsis")


def training_progress(run):
    config = run.get("config") or {}
    method = config.get("algorithm") or (
        "transformer" if run.get("schema") == "all-deck-causal-transformer-v1"
        else config.get("architecture") or run.get("schema") or "training")
    scope = run.get("scope")
    return f"{scope + '/' if scope else ''}{method} step={run.get('step', 0)}"


@lru_cache(maxsize=16384)
def pixel_style(r, g, b, r2, g2, b2):
    return Style(color=Color.from_rgb(r, g, b), bgcolor=Color.from_rgb(r2, g2, b2))


def preview_cells(width, height, columns, rows):
    """Fit portrait pixels to cells approximately twice as tall as they are wide."""
    if columns < 1 or rows < 1:
        return 0, 0
    ratio = min(columns / width, rows * 2 / height)
    return max(1, int(width * ratio)), max(1, int(height * ratio) // 2)


def frame_text(image, columns, rows):
    w, h = preview_cells(image.shape[1], image.shape[0], columns, rows)
    if not w or not h:
        return Text("")
    # Quadrants retain twice the horizontal detail of half blocks. Each cell has
    # two colors; select the least-error partition of its four real RGB samples.
    pixels = cv2.resize(image, (w * 2, h * 2), interpolation=cv2.INTER_AREA)
    cells = pixels[:, :, ::-1].reshape(h, 2, w, 2, 3).transpose(0, 2, 1, 3, 4)
    cells = cells.reshape(-1, 4, 3).astype(np.float32)
    masks = (1, 3, 5, 7, 9, 11, 13)
    glyphs = ("\u2598", "\u2580", "\u258c", "\u259b", "\u259a", "\u259c", "\u2599")
    best_error = np.full(len(cells), np.inf, dtype=np.float32)
    best_colors = np.empty((len(cells), 6), dtype=np.uint8)
    best_glyph = np.empty(len(cells), dtype=np.uint8)
    for index, mask in enumerate(masks):
        foreground = np.array([bool(mask & (1 << bit)) for bit in range(4)])
        fg = cells[:, foreground].mean(axis=1)
        bg = cells[:, ~foreground].mean(axis=1)
        reconstructed = np.where(foreground[None, :, None], fg[:, None], bg[:, None])
        error = ((cells - reconstructed) ** 2).sum(axis=(1, 2))
        improved = error < best_error
        best_error[improved] = error[improved]
        best_colors[improved] = np.rint(np.concatenate((fg[improved], bg[improved]), axis=1))
        best_glyph[improved] = index
    lines = []
    for y in range(h):
        line = Text(no_wrap=True, overflow="crop")
        for x in range(w):
            index = y * w + x
            line.append(glyphs[best_glyph[index]],
                        style=pixel_style(*(int(v) for v in best_colors[index])))
        lines.append(line)
    return Group(*lines)


class Form(ModalScreen):
    DEFAULT_CSS = """
    Form { align: center middle; background: #000000 60%; }
    Form > Vertical { width: 62; max-width: 95%; height: auto; max-height: 95%;
                      border: solid #697e83; background: #1a1d1e; padding: 1 2; overflow-y: auto; }
    Form Label { height: 1; margin-bottom: 1; }
    Form Input { height: 3; margin-bottom: 1; border: solid #465357; background: #121516; }
    Form Input:focus { border: solid #bd89d4; }
    Form Button { height: 3; width: 100%; background: #293238; border: none; }
    """

    def __init__(self, title, fields, submit_label="Apply", notice=None):
        super().__init__()
        self.title_text, self.fields, self.submit_label = title, fields, submit_label
        self.notice = notice

    def compose(self):
        with Vertical():
            yield Label(self.title_text)
            if self.notice:
                yield Static(self.notice)
            for key, label, value in self.fields:
                yield Input(value=value, placeholder=label, id=f"field-{key}")
            yield Button(self.submit_label, id="form-submit")

    def on_mount(self):
        self.query_one(Input).focus()

    @on(Button.Pressed, "#form-submit")
    @on(Input.Submitted)
    def submit(self):
        self.dismiss({key: self.query_one(f"#field-{key}", Input).value for key, _, _ in self.fields})


class Picker(ModalScreen):
    DEFAULT_CSS = """
    Picker { align: center middle; background: #000000 60%; }
    Picker > Vertical { width: 80; max-width: 95%; height: auto; max-height: 85%;
                        border: solid #697e83; background: #1a1d1e; padding: 1; }
    Picker Label { height: 1; margin-bottom: 1; }
    Picker OptionList { height: auto; max-height: 20; background: #1a1d1e; border: none; }
    """

    def __init__(self, title, rows):
        super().__init__()
        self.title_text, self.rows = title, rows

    def compose(self):
        with Vertical():
            yield Label(self.title_text)
            yield OptionList(*(Option(Text(label), id=str(i)) for i, (_, label) in enumerate(self.rows)))

    def on_mount(self):
        self.query_one(OptionList).focus()

    def on_option_list_option_selected(self, event):
        self.dismiss(self.rows[event.option_index][0])


class OracleTerminal(App):
    TITLE = "Clash Royale AI | Oracle"
    ENABLE_COMMAND_PALETTE = False
    CSS = """
    Screen { background: #191c1d; color: #d9dcda; padding: 0 1; }
    #columns { height: 1fr; overflow-x: auto; }
    #monitor { width: 1fr; min-width: 28; height: 100%; }
    #identity { height: 3; }
    #meters { height: 1; }
    #history { height: 4; border-top: dashed #6a6e70; margin-top: 1; }
    #latency { height: 1; }
    #decision { height: 3; border-top: solid #45616a; }
    #events { height: 1fr; min-height: 3; border-top: dashed #6a6e70;
              background: #191c1d; scrollbar-size: 1 1; padding: 0;
              scrollbar-color: #4a5356; scrollbar-background: #191c1d;
              scrollbar-corner-color: #191c1d; }
    #training { height: 2; border-top: dashed #6a6e70; color: #a6b7bb; display: none; }
    #monitor.compact #history { margin-top: 0; }
    #keys { height: 1; color: #829195; background: #141719; }
    #command { height: 3; border: solid #536d76; background: #121516; display: none; }
    #preview { width: 26; min-width: 0; height: 100%; border-left: solid #45616a;
               padding-left: 1; display: none; overflow: hidden; }
    #board { width: 26; min-width: 0; height: 100%; border-left: solid #45616a;
             padding-left: 1; display: none; overflow: hidden; }
    """
    BINDINGS = [
        Binding("escape", "stop", "STOP", priority=True),
        Binding("ctrl+c,ctrl+q", "leave", "Quit", priority=True),
        Binding("q", "leave", "Quit"),
        Binding("space", "toggle", "Start/stop"),
        Binding("full_stop", "step", "Step"),
        Binding("c", "connect", "Connect"),
        Binding("m", "model", "Model"),
        Binding("d", "deck", "Deck"),
        Binding("t", "train", "Train"),
        Binding("k", "calibrate", "Calibrate"),
        Binding("x", "cancel", "Cancel worker"),
        Binding("v", "preview", "Preview"),
        Binding("b", "terminal_preview", "Cell preview"),
        Binding("g", "board_preview", "Board inspector"),
        Binding("colon", "command", "Command"),
        Binding("question_mark", "help", "Help"),
    ]

    def __init__(self, service=None, serial=None, model=None, profile=None, preview=False, poll=True,
                 preview_mode="terminal", auto_start=False, auto_play=False, practice=False,
                 automatic=True, board_preview=False, placement_mode=None, placement_checkpoint=None):
        super().__init__()
        self.service = service or ConsoleService()
        self.boot_serial, self.boot_model, self.boot_profile = serial, model, profile
        self.boot_placement_mode, self.boot_placement_checkpoint = placement_mode, placement_checkpoint
        self.preview_enabled, self.poll = preview, poll
        self.preview_mode, self.auto_start = preview_mode, auto_start
        self.auto_play = auto_play
        self.automatic = automatic
        self.practice = practice
        self.native_preview = NativePreview()
        self.board_preview_enabled = board_preview
        self.snapshot = None
        self._refreshing = False
        self._seen_events = set()
        self._event_start = utc()
        self._last_preview = None
        self._last_preview_at = 0.
        self._refresh_error = None
        self._oracle_closing = False

    def compose(self) -> ComposeResult:
        with Horizontal(id="columns"):
            with Vertical(id="monitor"):
                yield Static(id="identity")
                yield Static(id="meters")
                yield Static(id="history")
                yield Static(id="latency")
                yield Static(id="decision")
                yield RichLog(id="events", min_width=1, max_lines=500, wrap=True,
                              markup=False, highlight=False)
                yield Static(id="training")
            yield Static(id="board")
            yield Static(id="preview")
        yield Input(placeholder="command", id="command")
        yield Static(id="keys")

    def on_mount(self):
        self.fit_terminal()
        self.query_one("#events", RichLog).focus()
        self.write("[state] disarmed / research")
        self.render_snapshot({"controller": self.service.controller.status(), "diagnostics": {},
                              "runs": [], "datasets": [], "jobs": [], "events": []})
        if self.preview_enabled:
            if self.preview_mode == "native":
                self.native_preview.start()
            else:
                self.query_one("#preview").display = True
        if self.board_preview_enabled:
            self.query_one("#board").display = True
        self.fit_terminal()
        self.call_after_refresh(self.fit_terminal)
        if self.poll:
            self.set_interval(.25, self.fast_refresh)
            self.set_interval(1.0, self.request_refresh)
            self.request_refresh()
            self.run_worker(self.bootstrap(), group="startup")

    def _native_viewport(self):
        return None if self.is_headless else windows_viewport()

    async def _on_resize(self, event):
        # Textual's Windows driver forwards WINDOW_BUFFER_SIZE_EVENT dimensions.
        # A console buffer can be wider/taller than its visible viewport.
        viewport = self._native_viewport()
        if viewport is not None and viewport != event.size:
            event.stop()
            event = events.Resize(viewport, viewport)
        await super()._on_resize(event)
        self._last_preview = None
        self._last_preview_at = 0.
        self.call_after_refresh(self.fit_terminal)

    def fit_terminal(self):
        for monitor in self.query("#monitor"):
            monitor.set_class(self.size.height < 34 or self.size.width < 90, "compact")
        panels = [self.query_one(selector, Static) for selector in ("#board", "#preview")]
        visible = [panel for panel in panels if panel.display]
        if visible:
            container = self.query_one("#columns")
            # Mount/resize can precede the first container layout. Do not persist
            # a border-only preview from that transient zero-sized measurement.
            width = container.content_size.width or max(0, self.size.width - 2)
            height = container.content_size.height or max(
                0, self.size.height - 1 - (3 if self.query_one("#command").display else 0))
            if not width or not height:
                return False
            log_width = max(28, round(width * .36)) if len(visible) > 1 else 28
            columns = max(0, (width - log_width) // len(visible) - 2)
            rows = max(0, height - 1)
            with self.service.controller.lock:
                frame = self.service.controller.frame
                height, width = frame.image.shape[:2] if frame else (1600, 900)
            changed = False
            for panel in visible:
                image_width, image_height = (18, 32) if panel.id == "board" else (width, height)
                cells, _ = preview_cells(image_width, image_height, columns, rows)
                target = cells + 2  # Divider and left padding.
                if panel.styles.width is None or panel.styles.width.value != target:
                    panel.styles.width = target
                    changed = True
            if changed:
                self._last_preview = None
                self._last_preview_at = 0.
                self.call_after_refresh(self.render_preview)
                return True
        return False

    async def bootstrap(self):
        epoch = self.service.control_epoch
        placement = None
        if self.boot_placement_mode or self.boot_placement_checkpoint:
            placement = "positioning " + (self.boot_placement_mode or "shadow")
            if self.boot_placement_checkpoint:
                placement += f' "{self.boot_placement_checkpoint}"'
        for command in (f"connect {self.boot_serial}" if self.boot_serial else None,
                        f"model {self.boot_model}" if self.boot_model else None,
                        f"profile {self.boot_profile}" if self.boot_profile else None,
                        placement,
                        "practice" if self.practice else None):
            if command:
                if epoch != self.service.control_epoch:
                    return
                if await self.execute(command, epoch) is False:
                    return
        should_start = (self.auto_start or self.auto_play
                        or self.automatic and bool(self.service.saved_authorization()))
        if should_start and epoch == self.service.control_epoch:
            await self.execute("start" if self.automatic or self.auto_play else "dry-run", epoch)

    def write(self, line):
        style = "#de9a92" if line.startswith("[error]") else GOLD if line.startswith("[play]") else WHITE
        text = Text(line, style=style)
        end = line.find("]")
        if end >= 0:
            text.stylize(CYAN if not line.startswith("[error]") else "#de9a92", 0, end + 1)
        self.query_one("#events", RichLog).write(text)

    def request_refresh(self):
        if not self._refreshing and not self._oracle_closing:
            self._refreshing = True
            self.run_worker(self.refresh_state(), group="refresh")

    async def refresh_state(self):
        try:
            snapshot = await asyncio.to_thread(self.service.snapshot)
            self.render_snapshot(snapshot)
            self._refresh_error = None
        except Exception as exc:
            message = f"[error] Refresh failed ({type(exc).__name__}): {exc}"
            if message != self._refresh_error:
                self.write(message)
            self._refresh_error = message
        finally:
            self._refreshing = False

    def fast_refresh(self):
        viewport = self._native_viewport()
        if viewport is not None and viewport != self.size:
            self.post_message(events.Resize(viewport, viewport))
            return
        if self.snapshot and not self._oracle_closing:
            self.snapshot["controller"] = self.service.controller.status()
            self.render_telemetry(self.snapshot["controller"])
            self.render_preview()

    def render_snapshot(self, snapshot):
        self.snapshot = snapshot
        self.render_telemetry(snapshot["controller"])
        diagnostics = snapshot.get("diagnostics", {})
        gpu = diagnostics.get("gpu")
        compute = gpu["name"].replace("NVIDIA GeForce ", "") if gpu else "GPU --"
        if gpu:
            compute += f" {gpu['used_mb'] / 1024:.1f}/{gpu['total_mb'] / 1024:.0f}G"
        compute += " CUDA" if diagnostics.get("cuda_available") else " CPU"
        active = next((j for j in snapshot.get("jobs", []) if j["status"] in ("starting", "running")), None)
        if active:
            p = active.get("progress", {})
            detail = f"{active['kind']} {p.get('fraction', 0) * 100:.0f}%"
            if "loss" in p:
                detail += f" loss={p['loss']:.3f} step={p['step']}"
        else:
            background = next((r for r in snapshot.get("runs", []) if r["status"] == "running"), None)
            detail = training_progress(background) if background else None
        training = self.query_one("#training", Static)
        training.display = detail is not None
        training.update(Text(f"[train] {compute} | {detail}" if detail else "",
                             style=CYAN, no_wrap=True, overflow="ellipsis"))
        for record in snapshot.get("events", []):
            if record.get("time", "") < self._event_start:
                continue
            key = (record["time"], record.get("kind"), record.get("message"))
            if key not in self._seen_events:
                self._seen_events.add(key)
                self.write(compact_event(record))
        if len(self._seen_events) > 1000:
            self._seen_events = {(r["time"], r.get("kind"), r.get("message"))
                                 for r in snapshot.get("events", [])}
        self.render_preview()

    def render_telemetry(self, status):
        width = self.query_one("#monitor").size.width or self.size.width
        narrow = width < 65
        reference = status.get("checkpoint") or "no model"
        checkpoint = reference.removeprefix("all/").split("/")[0]
        mode = "AUTOPLAY" if status.get("armed") else "dry-run" if status.get("running") else status["state"]
        automatic = status.get("automatic_autoplay")
        paused = automatic and status.get("autoplay_paused")
        if paused and not status.get("running"):
            mode = "PAUSED"
        elif automatic and not paused and not status.get("armed"):
            mode = "AUTO WAIT"
        result = status.get("match_result")
        if result and not status.get("running"):
            mode = result["outcome"].upper() + (" / interrupted" if status.get("error") else "")
            if automatic:
                mode += " / PAUSED" if paused else " / AUTO WAIT"
        elif status.get("autoplay_pending"):
            mode = "ARM PENDING"
        elif not status.get("armed") and not paused and not automatic:
            screen = (status.get("observation") or {}).get("screen")
            mode = {"result": "MATCH FINISHED", "lobby": "LOBBY",
                    "practice_menu": "TRAINING MENU", "training_confirm": "TRAINING SETUP"}.get(screen, mode)
        instance = status.get("instance")
        target = f"MuMu #{instance['index']}  " if instance else ""
        age = status.get("frame_age_ms")
        clock = (status.get("observation") or {}).get("clock") or {}
        elapsed = f"{clock['elapsed']:.0f}s" if clock.get("valid") else "---"
        input_state = ("ON" if (status.get("observation") or {}).get("valid")
                       and age is not None and age <= 500 else "WAIT") if status.get("armed") else (
                           "WAIT" if automatic and not paused else "OFF")
        time_line = f"time={elapsed} frame={status.get('frame_id') or '---'} age={age if age is not None else '---'}ms inputs={input_state}"
        title = "ANALYSIS | Royale Oracle"
        if narrow:
            title = f"ANALYSIS | {target.strip() or 'MuMu offline'}"
            checkpoint = f"{status.get('model_family', 'policy')}:{checkpoint.rsplit('-', 1)[-1]}"
            time_line = f"F:{status.get('frame_id') or '-'} {age if age is not None else '-'}ms INPUT:{input_state}"
            target = ""
        self.query_one("#identity", Static).update(Text(
            f"{title}\n[{mode}] {target}{checkpoint}\n{time_line}", style=WHITE,
            no_wrap=True, overflow="ellipsis"))
        observation = status.get("observation") or {}
        short_meters = width < 45
        bar_width = max(2, min(28, width - (15 if short_meters else 23)))
        self.query_one("#meters", Static).update(
            elixir_line("YOU" if short_meters else "ELIXIR", observation.get("elixir"),
                        bar_width, 4 if short_meters else 12))
        evidence = observation.get("hand_evidence") or []
        visible_hand = []
        for i, card in enumerate(observation.get("hand", [None] * 4)):
            recognized = DeckDetection.identity(evidence[i]) if i < len(evidence) else None
            visible_hand.append(card or (recognized + "*" if recognized else "?"))
        hand = " ".join(card[:5] if narrow else card for card in visible_hand)
        units = observation.get("entities") or []
        own_count = sum(e.get("team") == "own" for e in units)
        enemy_count = sum(e.get("team") == "enemy" for e in units)
        towers = observation.get("towers") or {}
        hp = lambda name: str(towers[name]["hp"]) if towers.get(name, {}).get("valid") else "?"
        self.query_one("#history", Static).update(Text(
            f"HAND {hand}\nUNITS +{own_count}/-{enemy_count}  ok={status.get('confirmed', 0)}\n"
            f"HP {hp('own_left')}/{hp('own_right')} : {hp('enemy_left')}/{hp('enemy_right')}", style=WHITE,
            no_wrap=True, overflow="ellipsis"))
        self.query_one("#latency", Static).update(latency_view(status))
        decision = status.get("decision") or {}
        if observation.get("deck_mismatch"):
            reason = observation.get("reason") or "Deck recognition is uncertain"
            if automatic and not paused:
                reason = "Autoplay will resume when the hand matches. " + reason
            decision = {"action": "WAIT", "reason": reason}
        if not observation.get("battle") and observation.get("screen") in (
                "result", "lobby", "practice_menu", "training_confirm"):
            decision = {"action": "WAIT", "reason": observation["reason"]}
        self.query_one("#decision", Static).update(Text(
            f"ACTION {decision.get('action', '---')}\n"
            f"{status.get('error') or decision.get('reason') or decision.get('state', 'waiting for valid observation')}",
            style=WHITE, no_wrap=True, overflow="ellipsis"))
        if self.size.width < 64:
            keys = "space start/stop m model t train esc STOP ? help"
        elif self.size.width < 110:
            keys = "space start/stop  m model  t train  g board  esc STOP  q quit"
        else:
            keys = "space start/stop  m model  t train  d deck  v view  g board  : cmd  ? help  esc STOP  q quit"
        self.query_one("#keys", Static).update(Text(keys, style=DIM))

    def render_preview(self):
        if self.native_preview.active:
            with self.service.controller.lock:
                self.native_preview.publish(self.service.controller.frame)
        widget = self.query_one("#preview", Static)
        board = self.query_one("#board", Static)
        if not widget.display and not board.display:
            return
        if self.fit_terminal():
            return
        if time.monotonic() - self._last_preview_at < .5:
            return
        with self.service.controller.lock:
            frame = self.service.controller.frame
            if frame is None:
                widget.update(Text("MUMU\nNo emulator frame", style=DIM,
                                   no_wrap=True, overflow="ellipsis"))
                board.update(Text("BOARD\nWaiting for capture", style=DIM,
                                  no_wrap=True, overflow="ellipsis"))
                return
            decision = self.service.controller.last_decision or {}
            profile = self.service.controller.profile
            observation = self.service.controller.observation or {}
            active = self.service.controller.running
            age = max(0, (time.monotonic() - frame.captured) * 1000)
            key = (frame.id, observation.get("frame_id"), age > 500,
                   widget.size, board.size, widget.display, board.display,
                   decision.get("id"), decision.get("state"))
            if key == self._last_preview:
                return
            self._last_preview = key
            self._last_preview_at = time.monotonic()
            image = frame.image.copy()
        aligned = observation.get("frame_id") == frame.id
        if board.display:
            board_observation = observation if aligned else {
                "frame_id": frame.id, "captured": frame.captured, "battle": False}
            scene = reconstruct(board_observation, profile, decision)
            label = "LIVE" if scene["fresh"] else "STALE" if observation.get("battle") and aligned else "WAIT"
            board.update(Group(Text(f"BOARD {label}", style=CYAN, no_wrap=True, overflow="ellipsis"),
                               board_text(scene, board.content_size.width,
                                          max(0, board.content_size.height - 1))))
            coverage = scene["coverage"]
            board.tooltip = (f"Blue: own. Red: enemy. X: proposed target. ?: unknown tower HP.\n"
                             f"Units {coverage['visible_units']}; "
                             f"tower HP {coverage['tower_hp_known']}/6. Motion is estimated.")
        if not widget.display:
            return
        if profile and aligned:
            image = overlay(image, observation, profile)
        if active and profile and aligned and age <= 500 and decision.get("frame_id") == frame.id and decision.get("tile"):
            point = profile.target(*decision["tile"])
            cv2.drawMarker(image, point, (80, 240, 240), cv2.MARKER_CROSS, 45, 3)
        widget.update(Group(Text(f"MUMU F:{frame.id} {age:.0f}ms", style=CYAN,
                                 no_wrap=True, overflow="ellipsis"),
                            frame_text(image, widget.content_size.width,
                                       max(0, widget.content_size.height - 1))))

    async def execute(self, command, epoch):
        succeeded = True
        try:
            lines = await asyncio.to_thread(self.service.execute, command, epoch)
            for line in lines:
                self.write(line)
        except Exception as exc:
            succeeded = False
            self.write(f"[error] {exc}")
        if self.poll:
            self.request_refresh()
        else:
            self.render_telemetry(self.service.controller.status())
        return succeeded

    def dispatch(self, command):
        self.run_worker(self.execute(command, self.service.control_epoch), group="commands")

    def action_stop(self):
        self.service.stop()
        if isinstance(self.screen, ModalScreen):
            self.screen.dismiss(None)
        self.query_one("#command", Input).display = False
        self.query_one("#command", Input).value = ""
        self.query_one("#events", RichLog).focus()
        self.write("[state] STOP / disarmed")
        self.render_telemetry(self.service.controller.status())
        self.call_after_refresh(self.fit_terminal)

    def action_toggle(self):
        status = self.service.controller.status()
        active = (status["automatic_autoplay"] and not status["autoplay_paused"]) or status["running"]
        self.dispatch("pause" if active else "start")

    def action_step(self):
        self.dispatch("step")

    def action_cancel(self):
        self.dispatch("cancel")

    def action_connect(self):
        instance = getattr(self.service.controller.adapter, "instance", None)
        value = str(instance["index"]) if instance else "auto"
        self.push_screen(Form("MuMu emulator / instance index",
                              [("instance", "auto, 0, 1, ...", value)], "Connect MuMu"),
                         lambda values: self.dispatch(f"connect {values['instance']}") if values else None)

    def action_model(self):
        async def choose():
            models = await asyncio.to_thread(self.service.models)
            if not models:
                self.write("[model] none / run download, prepare, train")
                return
            self.push_screen(Picker("Frozen policy / research",
                                    [(m["reference"], m["reference"]) for m in models]),
                             lambda ref: self.dispatch(f"model {ref}") if ref else None)
        self.run_worker(choose(), group="picker")

    def action_deck(self):
        profile = self.service.controller.profile
        if profile is None:
            self.write("[deck] Load a calibration profile first")
            return
        deck = profile.deck
        notice = "Match your in-game deck. Costs and spell rules update automatically. Inputs stay paused."
        try:
            deck = self.service.controller.detected_deck()
            notice = "All eight cards observed this battle. Review forms (-ev1/-hero), then save. Inputs stay paused."
        except ValueError:
            pass
        self.service.stop()
        self.push_screen(Form(
            "Current deck / eight cards",
            [("cards", "Comma-separated card IDs; -ev1 for evolution, -hero for hero",
              ",".join(deck))], "Save deck", notice=notice),
            lambda values: self.dispatch("deck " + values["cards"]) if values else None)

    def action_train(self):
        fields = [("method", "bc or bc_cql", "bc"), ("steps", "Steps", "10000"),
                  ("seed", "Seed", "42"), ("device", "cuda:0 or cpu", "cuda:0")]
        def chosen(values):
            if values:
                self.dispatch("train " + " ".join(values[k] for k in ("method", "steps", "seed", "device")))
        self.push_screen(Form("ALL CARDS / method, steps, seed, device", fields, "Train",
                              notice="Pause automatic play before training. Default device: cuda:0."), chosen)

    def action_calibrate(self):
        def chosen(values):
            if values:
                self.dispatch(f"calibrate {values['cards']}")
        self.push_screen(Form("Calibrate / four visible card IDs, left to right",
                              [("cards", "hog-rider,musketeer,cannon,fireball", "")], "Freeze & select"), chosen)

    def action_preview(self):
        if self.preview_mode == "terminal":
            self.action_terminal_preview()
        elif self.native_preview.active:
            self.native_preview.close()
        else:
            self.native_preview.start()
            self.render_preview()

    def action_terminal_preview(self):
        widget = self.query_one("#preview", Static)
        widget.display = not widget.display
        self._last_preview = None
        self._last_preview_at = 0.
        self.fit_terminal()
        self.render_preview()

    def action_board_preview(self):
        board = self.query_one("#board", Static)
        board.display = not board.display
        self._last_preview = None
        self._last_preview_at = 0.
        self.fit_terminal()
        self.render_preview()

    def action_command(self):
        widget = self.query_one("#command", Input)
        widget.display = True
        widget.focus()
        self.call_after_refresh(self.fit_terminal)

    @on(Input.Submitted, "#command")
    def submit_command(self, event):
        command = event.value.strip()
        event.input.value = ""
        event.input.display = False
        self.call_after_refresh(self.fit_terminal)
        self.query_one("#events", RichLog).focus()
        if command:
            self.dispatch(command)

    def action_help(self):
        self.push_screen(Picker("Commands / Esc closes and disarms", [(None, line) for line in HELP]))

    def action_leave(self):
        self._oracle_closing = True
        self.service.close()
        self.native_preview.close()
        self.exit()

    def on_unmount(self):
        if not self._oracle_closing:
            self.service.close()
            self.native_preview.close()


def run_terminal(**kwargs):
    OracleTerminal(**kwargs).run()
