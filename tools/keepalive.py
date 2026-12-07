"""Keep Roblox from idle-disconnecting (20 min without input) during unattended tests.

Every `period` seconds, if no key event of ours went out recently, bring Roblox forward and tap a harmless key
(space = jump on foot / handbrake-ish in a car, released at once). Stops when Roblox quits.
  python tools/keepalive.py [period_s]
"""
import subprocess, sys, time
import Quartz
sys.path.insert(0, __import__("os").path.dirname(__file__) + "/..")
from lt2nav.autopilot import TAG

period = float(sys.argv[1]) if len(sys.argv) > 1 else 240.0
SPACE = 49


def roblox_running():
    return subprocess.run(["pgrep", "-x", "RobloxPlayer"], capture_output=True).returncode == 0


def front_is_roblox():
    out = subprocess.run(["osascript", "-e", 'tell application "System Events" to get name of first process whose frontmost is true'],
                         capture_output=True, text=True).stdout.strip()
    return out.startswith("Roblox")


src = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStatePrivate)
while roblox_running():
    subprocess.run(["osascript", "-e", 'tell application "Roblox" to activate'])
    time.sleep(0.5)
    if front_is_roblox():          # never type into another app
        for down in (True, False):
            e = Quartz.CGEventCreateKeyboardEvent(src, SPACE, down)
            Quartz.CGEventSetIntegerValueField(e, Quartz.kCGEventSourceUserData, TAG)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, e)
            time.sleep(0.08)
        print(time.strftime("%H:%M:%S"), "tap", flush=True)
    time.sleep(period)
