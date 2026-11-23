"""Independent safety layer used by every controller.

Controllers only *request* a green phase (an index into the program's green phases).
The safety layer decides what is actually applied:

* Valid phases only - a request outside the set of green phases is rejected.
* Minimum green - the current green cannot end before `min_green` seconds.
* Maximum green - the current green is ended after `max_green` seconds (optional).
* Yellow + all-red clearance - every switch goes green -> yellow -> all-red -> new green.
* Conflict-free movements - every applied signal state must be a subset of one of the
  conflict-free green states that netconvert generated for the junction. Yellow and
  all-red states are built as subsets of the old green state, so they are conflict-free
  by construction; `is_safe` checks this explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass

GREEN = "Gg"


def green_links(state: str) -> set[int]:
    return {i for i, c in enumerate(state) if c in GREEN}


@dataclass
class Decision:
    action: int               # the green phase that will actually run
    requested: int            # what the controller asked for
    override: str | None      # reason the request was changed, if it was


class SafetyLayer:
    def __init__(self, green_states: list[str], yellow_time: int, all_red_time: int,
                 min_green: int, max_green: int | None):
        if not green_states:
            raise ValueError("No green phases found in the traffic-light program")
        lengths = {len(s) for s in green_states}
        if len(lengths) != 1:
            raise ValueError("Green states have different lengths")
        self.green_states = list(green_states)
        self.yellow_time = int(yellow_time)
        self.all_red_time = int(all_red_time)
        self.min_green = int(min_green)
        self.max_green = int(max_green) if max_green else None
        self._safe_sets = [green_links(s) for s in self.green_states]

    @property
    def n_actions(self) -> int:
        return len(self.green_states)

    def is_safe(self, state: str) -> bool:
        """A state is safe if its green links are a subset of some conflict-free green phase."""
        g = green_links(state)
        return any(g <= safe for safe in self._safe_sets)

    def resolve(self, current: int, elapsed: float, requested) -> Decision:
        try:
            req = int(requested)
        except (TypeError, ValueError):
            return Decision(current, -1, "invalid_action")
        if not 0 <= req < self.n_actions:
            return Decision(current, req, "invalid_action")
        if req != current and elapsed < self.min_green:
            return Decision(current, req, "min_green")
        if req == current and self.max_green and elapsed >= self.max_green:
            return Decision((current + 1) % self.n_actions, req, "max_green")
        return Decision(req, req, None)

    def transition(self, from_action: int, to_action: int) -> list[tuple[str, int]]:
        """Clearance states (state, duration) to run before switching from one green to another."""
        if from_action == to_action:
            return []
        a, b = self.green_states[from_action], self.green_states[to_action]
        stopping = [i for i in range(len(a)) if a[i] in GREEN and b[i] not in GREEN]
        if not stopping:  # nothing loses its green: no clearance needed
            return []
        yellow = "".join(
            "y" if i in stopping else (a[i] if a[i] in GREEN else "r") for i in range(len(a))
        )
        all_red = "".join(
            a[i] if (a[i] in GREEN and b[i] in GREEN) else "r" for i in range(len(a))
        )
        seq = [(yellow, self.yellow_time)]
        if self.all_red_time > 0:
            seq.append((all_red, self.all_red_time))
        for state, _ in seq:
            assert self.is_safe(state), f"unsafe clearance state {state}"
        return seq
