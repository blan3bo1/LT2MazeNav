"""Hold key combos for set times in Roblox (manual test driving):  python tools/drive.py s:1.2 sa:0.8 w:2
Each step is KEYS:SECONDS (keys from w a s d; '-' = none). Events carry the autopilot's tag (not a take-over)."""
import subprocess, sys, time
import Quartz
sys.path.insert(0, __import__("os").path.dirname(__file__) + "/..")
from lt2nav.autopilot import TAG, KEYCODES

src = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStatePrivate)
def key(k, down):
    e = Quartz.CGEventCreateKeyboardEvent(src, KEYCODES[k], down)
    Quartz.CGEventSetIntegerValueField(e, Quartz.kCGEventSourceUserData, TAG)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, e)
front = subprocess.run(["osascript", "-e", 'tell application "System Events" to get name of first process whose frontmost is true'],
                       capture_output=True, text=True).stdout.strip()
if not front.startswith("Roblox"):
    sys.exit("Roblox is not in front: " + front)
for step in sys.argv[1:]:
    ks, s = step.split(":")
    ks = "" if ks == "-" else ks
    for k in ks: key(k, True)
    time.sleep(float(s))
    for k in ks: key(k, False)
