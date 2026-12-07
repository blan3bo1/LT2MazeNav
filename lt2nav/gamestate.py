"""Is the Roblox player currently inside a Lumber Tycoon 2 server?  Read from the client's own log files.

The pose network can't tell a Roblox menu page from a dark cave (it never saw menus), so the overlay asks the
log instead: the last "Joining game ... place <id>" line versus the last "leaveUGCGameInternal" (back to the app).
"""
import re
import time
from pathlib import Path

LOG_DIRS = [Path.home() / "Library" / "Logs" / "Roblox"]   # the backend passes its own OS's folders
LT2_PLACES = {13822889, 581154537}   # the join place teleports into the game-server place
JOIN = re.compile(rb"! Joining game '[^']*' place (\d+)")
LEAVE = re.compile(rb"leaveUGCGameInternal")   # Client:Disconnect also fires after a teleport join


class GameState:
    def __init__(self, places=LT2_PLACES, recheck=1.0, log_dirs=None):
        self.places, self.recheck = set(places), recheck
        self.log_dirs = [Path(d) for d in (log_dirs or LOG_DIRS)]
        self.path = None
        self.offset = 0
        self.current = None        # place id of the joined game, or None
        self._t = 0.0

    def _newest_log(self):
        logs = []
        for d in self.log_dirs:
            try:
                logs += [p for p in d.glob("*Player*.log") if p.is_file()]
            except OSError:
                pass
        return max(logs, key=lambda p: p.stat().st_mtime) if logs else None

    def poll(self):
        """Returns True / False, or None when no player log exists (then don't gate on it)."""
        now = time.time()
        if now - self._t < self.recheck:
            return None if self.path is None else self.current in self.places
        self._t = now
        p = self._newest_log()
        if p is None:
            return None
        if p != self.path:
            self.path, self.offset, self.current = p, 0, None
        try:
            with open(p, "rb") as f:
                f.seek(self.offset)
                data = f.read()
        except OSError:
            return None
        cut = data.rfind(b"\n") + 1      # only whole lines; the rest is read next time
        data, self.offset = data[:cut], self.offset + cut
        for line in data.splitlines():
            m = JOIN.search(line)
            if m:
                self.current = int(m.group(1))
            elif LEAVE.search(line):
                self.current = None
        return self.current in self.places
