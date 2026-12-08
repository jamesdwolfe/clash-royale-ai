"""Interactive sandbox panel. Deliberately has no emulator/controller reference."""
from __future__ import annotations

from rich.text import Text
from textual import events, on
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Static

from royale.simulator import CARDS, DECK, Sandbox, scripted_action

OWN, ENEMY, MUTED = "#92bfc9", "#e8908b", "#667779"
SYMBOLS = {"knight": "k", "archers": "a", "minions": "m", "giant": "G",
           "mini-pekka": "P", "musketeer": "M"}


class Arena(Static):
    """Resize-aware tile map; mouse coordinates map only to this sandbox."""
    def __init__(self, lab, **kwargs):
        super().__init__(**kwargs)
        self.lab = lab
        self.grid_width, self.grid_height = 18, 32

    def refresh_board(self):
        self.grid_width = max(4, min(18, self.content_size.width // 2))
        self.grid_height = max(4, min(32, self.content_size.height))
        w, h = self.grid_width, self.grid_height
        cells = [[(" .", "#303d3c") for _ in range(w)] for _ in range(h)]

        def place(x, y, glyph, color):
            col = max(0, min(w - 1, round(x / 17 * (w - 1))))
            row = max(0, min(h - 1, round(y / 31 * (h - 1))))
            cells[row][col] = (glyph, color)

        for x in range(18):
            place(x, 15.5, "==" if 2 <= x <= 4 or 13 <= x <= 15 else "~~", "#457d9c")
        for tower in self.lab.env.towers:
            place(tower.x, tower.y, " K" if tower.name == "king" else " T",
                  "#384342" if tower.hp <= 0 else OWN if tower.side == 0 else ENEMY)
        for unit in self.lab.env.units:
            place(unit.x, unit.y, " " + SYMBOLS[unit.card], OWN if unit.side == 0 else ENEMY)
        if self.lab.target is not None:
            place(*self.lab.target, " X", "#e5d7a9")
        text = Text()
        for row, line in enumerate(cells):
            for glyph, color in line:
                text.append(glyph, style=color)
            if row < h - 1:
                text.append("\n")
        self.update(text)

    def on_click(self, event: events.Click):
        col, row = event.offset.x - self.styles.padding.left, event.offset.y - self.styles.padding.top
        if 0 <= col < self.grid_width * 2 and 0 <= row < self.grid_height:
            x = round((col // 2) * 17 / (self.grid_width - 1))
            y = round(row * 31 / (self.grid_height - 1))
            self.lab.deploy(x, y)
            event.stop()


class SimulationPanel(Vertical):
    DEFAULT_CSS = """
    SimulationPanel { height: 100%; border-left: solid #45616a; padding: 0 1; }
    #sim-title { height: 2; color: #e5d7a9; }
    #sim-state { height: 2; }
    #sim-arena { height: 1fr; min-height: 4; overflow: hidden; }
    #sim-hand { height: 3; }
    #sim-controls { height: 3; }
    SimulationPanel Button { min-width: 3; width: 1fr; height: 3; padding: 0;
                             border: none; background: #283337; }
    SimulationPanel Button.-selected { background: #51405b; }
    #sim-note { height: 2; color: #7e8788; }
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.env = Sandbox(seed=7)
        self.playing, self.selected, self.target = False, 0, None
        self.message = "Select card, then click a home tile"
        self.policy, self.hidden = None, None
        self.policy_label = "scripted / manual"

    def compose(self):
        yield Static(Text("SIMULATOR / ISOLATED\nApproximate / SIM ONLY",
                          no_wrap=True, overflow="ellipsis"), id="sim-title")
        yield Static(id="sim-state")
        yield Arena(self, id="sim-arena")
        with Horizontal(id="sim-hand"):
            for slot in range(4):
                yield Button(str(slot + 1), id=f"sim-card-{slot}")
        with Horizontal(id="sim-controls"):
            yield Button("Run", id="sim-run")
            yield Button("Step", id="sim-step")
            yield Button("Reset", id="sim-reset")
        yield Static(id="sim-note")

    def on_mount(self):
        self.set_interval(.5, self.tick)
        self.redraw()

    def on_resize(self):
        self.call_after_refresh(self.redraw)

    def redraw(self):
        if not self.is_mounted:
            return
        outcome = ("DRAW" if self.env.winner is None else "WIN" if self.env.winner == 0 else "LOSS")
        state = outcome if self.env.done else "RUN" if self.playing else "PAUSED"
        self.query_one("#sim-state", Static).update(
            Text(f"{state} {self.env.elapsed:.0f}s  elixir {self.env.elixir[0]:.1f}/10\n"
                 f"{self.policy_label}", style=OWN, no_wrap=True, overflow="ellipsis"))
        for slot, card in enumerate(self.env.hands[0]):
            button = self.query_one(f"#sim-card-{slot}", Button)
            label = {"mini-pekka": "PEK", "musketeer": "Mus", "fireball": "Fire",
                     "knight": "Kni", "archers": "Arc", "minions": "Min",
                     "giant": "Gia", "arrows": "Arr"}[card]
            short = {"arrows": "Aw", "archers": "Ar", "minions": "Mi", "mini-pekka": "Pk",
                     "musketeer": "Mu", "knight": "Kn", "giant": "Gi", "fireball": "Fi"}[card]
            button.label = f"{short}{CARDS[card].cost}" if self.size.width < 40 else f"{label} {CARDS[card].cost}"
            button.tooltip = f"{card} / {CARDS[card].cost} elixir / sandbox only"
            button.set_class(slot == self.selected, "-selected")
        self.query_one("#sim-run", Button).label = "Pause" if self.playing else "Run"
        self.query_one("#sim-note", Static).update(Text(self.message, style=MUTED,
                                                      no_wrap=True, overflow="ellipsis"))
        self.query_one(Arena).refresh_board()

    def stop(self):
        self.playing = False
        self.redraw()

    def tick(self):
        if self.playing:
            self.step()

    def step(self):
        if self.env.done:
            self.stop()
            return
        if self.policy:
            action, self.hidden = self.policy.act(self.env, self.hidden)
        else:
            action = scripted_action(self.env)
        self.env.play(action)
        self.env.play(scripted_action(self.env, 1, "pressure"), 1)
        self.env.advance(2.)
        if self.env.done:
            self.playing = False
        self.redraw()

    def deploy(self, x, y):
        card = self.env.hands[0][self.selected]
        action = 2 + DECK.index(card) * 576 + y * 18 + x
        try:
            self.env.play(action)
        except ValueError:
            self.message = "Illegal sandbox tile, cost, or finished game"
        else:
            self.target = (x, y)
            self.message = f"SIM ONLY: {card} [{x}, {y}]"
        self.redraw()

    @on(Button.Pressed)
    def control(self, event):
        identity = event.button.id or ""
        if not identity.startswith("sim-"):
            return
        event.stop()
        if identity.startswith("sim-card-"):
            self.selected = int(identity.rsplit("-", 1)[-1])
        elif identity == "sim-run":
            self.playing = not self.playing and not self.env.done
        elif identity == "sim-step":
            self.step()
        elif identity == "sim-reset":
            self.env.reset(self.env.seed + 1)
            self.playing, self.target, self.hidden = False, None, None
            self.message = "New seeded sandbox; MuMu unchanged"
        self.redraw()
