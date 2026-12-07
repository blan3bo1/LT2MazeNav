# LT2 Maze Nav

AR navigation arrows over the Roblox **Lumber Tycoon 2** window (macOS, Windows, Linux/X11), guiding you through
the Tropics cave maze to the **Cavecrawler Cavern**, the **Fine Arts Shop**, or back out to the **maze entrance**,
using whichever maze door is open today, or to any spot you click on the map. A sat-nav style HUD shows
turn-by-turn directions and a minimap, and an optional **autopilot** drives the car along the route.
No game memory is read: everything comes from the picture on screen.

**Exact position.** Roblox's built-in debug stats (Shift+F3, "Streaming" page; **fn+Shift+F3** on a Mac whose top
row is media keys) show your character's world position. When they're on screen, the app reads the position from
them (`lt2nav/statspanel.py`) instead of estimating it from the picture, and it opens them itself (Shift+F3, then
Shift+1 until the coordinates page) while Roblox is the active window; turn that off under Display. Without them it
falls back to the picture-based tracking below. Tested on macOS only so far.

> [!WARNING]
> **Early release, not thoroughly tested.** Expect bugs. The macOS version was used in-game during development;
> the Windows and Linux versions build and pass automated checks but haven't been tried against the real game yet.
> In particular, reading your position from Roblox's debug stats (new in 0.3) has only been tested on macOS: on
> Windows and Linux it may not work just yet. If it doesn't, the app falls back to its picture-based tracking.
>
> **Completely vibecoded.** The code was written by an AI coding assistant (Claude), directed and play-tested by
> a human but not reviewed line by line. Read it, and use it, with that in mind.

**[Download the latest version →](https://github.com/lt2wiki/LT2MazeNav/releases/latest)** for macOS (Apple
silicon), Windows 10/11 or Linux (X11). Installation steps, permissions and how to check your download are on the
release page. No account and no analytics: the only network access is a one-time, checksum-verified download of
the model file from this repo's releases. Not affiliated with Roblox Corporation.

## Run the overlay (from source)

```bash
python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt     # once (training / export: requirements-dev.txt)
.venv/bin/pip install --no-deps windows-capture==2.0.1                    # Windows only
.venv/bin/python -m lt2nav --dest fineart      # or --dest cavern / --dest entrance
```

`python -m lt2nav` starts the overlay for the OS: the Cocoa app on macOS (`lt2nav/overlay_app.py`), the Qt app on
Windows / Linux (`lt2nav/qt_app.py`; `LT2_UI=qt` runs it on macOS too, for testing). Both share `lt2nav/worker.py`;
the OS-specific capture / keyboard code is in `lt2nav/backends/` (`mac.py`, `win.py`, `x11.py`).

- The menu (menu bar item **LT2 Nav** on macOS, tray icon elsewhere) switches the destination, opens the map,
  turns the autopilot on/off, sets display options, pauses, or quits.
- **HUD** (`lt2nav/hud.py`, drawn by both front ends): turn-by-turn box ("Turn left · 60 studs",
  `lt2nav/directions.py`, announced only where there's a choice of way), minimap with zoom buttons (heading-up, or
  the whole maze north-up), and a big map (click the minimap) where clicking a spot sets a waypoint and clicking a
  dot picks a destination. Arrows, minimap and directions can each be turned off (Display menu); settings are kept
  in `settings.json` in the per-user folder.
- The overlay only shows while Roblox is the front app. The arrows are click-through; the HUD window takes clicks
  without taking focus from Roblox (a non-activating panel on macOS, `WS_EX_NOACTIVATE` on Windows, no input focus
  on X11), so the game keeps the keyboard.
- **Screen sharing / streams.** The overlay is visible to Discord / OBS by default (Display > Visible in screen
  sharing). The app's own capture reads only the Roblox window's picture (Quartz on macOS, Windows Graphics Capture
  via `windows-capture` on Windows, XGetImage of the window on Linux), so the overlay never ends up in the frames
  the network sees. Turning visibility off hides the overlay from all capture (on Windows this also switches the
  app back to a screen copy with the overlay excluded).
- `--door N` overrides today's door slot (0-7) if the in-game schedule ever differs.
- First launch: macOS may need **Screen Recording** permission for the terminal/Python.
- Outside an LT2 server (menus, other games) it shows "Waiting for Lumber Tycoon 2…": it reads the Roblox client
  log (places 13822889 and 581154537) to know when you've joined (`lt2nav/gamestate.py`).

**Models.** The networks are listed in `lt2nav/modelstore.py` (`MODELS`), each pinned to the SHA-256 of its release
file. The app runs them with ONNX Runtime (`lt2nav/netio.py`): `tools/export_model.py` turns a training checkpoint
into float16 safetensors, `tools/export_onnx.py` turns that into an ONNX graph with float16 weights (both formats
are plain data: loading them can't run code, unlike a `.pt` pickle). Packaged builds only take the verified ONNX
files, which they download on first launch from the `models-2` release; a source checkout with PyTorch installed
(`requirements-dev.txt`) also runs the safetensors / `.pt` files. Menu > Model switches network; the choice is saved in `models/active.txt` (per-user folder in
packaged builds). With `--debug`, `echo model:v3 > logs/cmd.txt` does the same.

**Where files go.** Read-only data comes from the checkout / app bundle; caches, downloaded models and logs go to a
per-user folder in packaged builds (`lt2nav/paths.py`; the checkout folder when run from source).

## Releases

Downloads are this repo's GitHub releases.

1. `git tag v0.1.0 && git push origin v0.1.0`. GitHub Actions (`.github/workflows/build.yml`) builds macOS (arm64),
   Windows and Linux with PyInstaller (`packaging/lt2nav.spec`), runs each build's `--selftest`, and attaches the
   archives with SHA-256 checksums and keyless Sigstore signatures.
2. `tools/release.sh v0.1.0` downloads those and creates a **draft** release with
   `SHA256SUMS.txt` and the notes from `packaging/RELEASE_NOTES.md`. Review it, then publish.
3. New model: `tools/export_model.py models/<name>.pt`, then `tools/export_onnx.py models/<name>.f16.safetensors`;
   pin both printed hashes in `lt2nav/modelstore.py`, bump the `models-N` tag in `DOWNLOAD_BASE`, then
   `tools/release.sh models-N` (publish it before tagging the app: the CI self-tests download it).

No paid signing: the macOS app is ad-hoc signed (users click "Open Anyway" once) and the Windows exe is unsigned
(SmartScreen "Run anyway"); the release notes walk users through both.

## Autopilot

Press **F8** (or LT2 Nav → Autopilot) while the blue route is showing. It presses W/A/S/D in the Roblox window:
- steers toward the route ~12-24 studs ahead, slows for bends, reverses to turn around if the route is behind,
  backs up if it stops making progress;
- learns how hard your car accelerates while driving (in LT2 that depends on the framerate), so it holds a
  steady ~16 studs/s on any machine;
- if guidance drops out ("Localizing…") it coasts briefly, then explores: it steers toward the most open floor in
  the network's local floor map (no position needed), backing out with lock when blocked, so the tracker sees new
  corridor shapes; it gives up after 60 s; it stops when
  Roblox isn't the front app, and switches itself off on arrival;
- **pressing W, A, S, D, an arrow key or space yourself takes over** (switches it off). F8 again resumes.

macOS needs **Accessibility** permission for the app that runs the command (System Settings → Privacy &
Security → Accessibility), both to press keys and to notice F8 / your take-over keys.
Tested in the live game (drove from the maze entrance to the Fine Arts Shop) and in a simulator
(`tools/sim_autopilot.py`); keep a hand near the keyboard anyway.

**Camera zoom matters:** the network was trained with the camera close behind the car (the car fills the lower
middle of the picture). Zoomed far out it can't make out the corridor and never localizes; the HUD then says
"zoom in (I key / scroll)", and the autopilot presses I itself.

The HUD shows "Localizing…" until the tracker is sure where you are. Keep driving: corridor shapes are what it
recognises, and big open halls are the hardest places.

## How it works

1. **Pose network** (`lt2nav/model.py`, ResNet34) predicts from each frame: camera heading, pitch, height, whether
   you're in the maze, a coarse position guess, and a **32×32 top-down map of drivable floor** around the camera.
2. **Layout matching** (`lt2nav/bevmatch.py`): the predicted top-down map is slid over the real maze floor map
   (FFT cross-correlation, every height band) to score every position.
3. **Road-constrained tracking** (`lt2nav/graphtrack.py`): the position belief lives on the maze's drivable
   surface graph (4-stud nodes linked only where a car can actually drive), so it can't pass through walls,
   jump levels or cross closed doors. The reported position follows the best place reachable by road since the
   last frame; it only switches elsewhere when the evidence clearly and persistently says so, and guidance is
   hidden while that happens (it must win for 3 frames and 1 s). Blank frames (loading, camera inside a wall)
   are coasted through. Movement per frame is limited by speed and acceleration, frames where the picture
   barely changes count for little (so a parked car doesn't drift), and one bad match can't outvote the rest.
4. **Fine pose** (`lt2nav/bevrefine.py`): the predicted floor map is correlated with the maze map over a fine grid
   of heading (±8°) and along/across-corridor offsets (±4 studs) around the tracker's pose, so the drawn camera
   agrees with the walls the network sees, not just the 4-stud graph node.
5. **Stabilisation** (`lt2nav/stabilize.py`, `lt2nav/keystate.py`): a motion-model Kalman filter (`MotionFilter`)
   that also reads which driving keys are held (W/S/A/D or arrows, sampled at 200 Hz): steering predicts the turn,
   throttle the speed. It freezes the pose when the car is parked (no keys and an unchanging picture), and
   dead-reckons for up to 6 s / 60 studs when tracking drops (open slopes). Corrections are blended over 0.25 s.
   Steering right (D) *decreases* the yaw, so the steering gain is negative; until Dec 6 the rule had the sign
   backwards (and the online fit could not flip it), so every steer was predicted the wrong way and corrected by
   the camera. `LT2_MOTION=learned` swaps the rules for a small learned model (`tools/train_motion.py`, trained on
   recorded runs: mirror-symmetric, trained on 1.6 s rollouts). It dead-reckons better on the car it was trained on
   (3 s coasting: 11 vs 20 studs, 5° vs 34° on a held-out run) but tracked worse with a different car, so it is off.
   A heading reading that jumps >40° from the motion model is ignored for up to 2.5 s (the network occasionally
   flips its heading by ~100° for a second), and the tracker only re-locks to a place out of driving reach of
   its last confident fix if the evidence holds 2 s longer. Also: the route is one fixed
   world-space line that is only re-planned when you leave it; the ribbon is redrawn at 30 Hz from the pose
   extrapolated between tracker updates; guidance turns on/off with hysteresis and fades in.
6. **Routing** (`lt2nav/router.py`): shortest drivable routes for each of the 8 door slots, precomputed from the
   place's parts (`lt2nav/voxel.py`, `navgraph.py`). Door schedule: `lt2nav/world.py`.
7. **AR drawing** (`lt2nav/ar.py`): the next ~140 studs of route are projected with the estimated camera into a
   blue ribbon with chevrons and a turn sign; hidden where walls block the view.

Door slot 5 has no cavern route in the map data (Blockade5 is missing); Fine Arts is reachable every day.

## Accuracy (20 rendered test drives, 2,399 frames, `tools/eval_drives2.py`)

- Position: median error 10 studs, 73% of frames within 24 studs; heading median 2.7°.
- Arrows are only drawn when the top position candidates agree on the direction (`lt2nav/gate.py`):
  shown on 78% of frames; 97% of those point the right way (<30°), 1.2% badly wrong (>60°).
- Not yet tested on the live game: these numbers come from Studio renders of the map, so lighting,
  graphics quality and UI on the real servers may lower them.

## What you see (`tools/eval_engine.py`, whole pipeline on the 20 test drives, blank frames excluded)

- Arrows shown on 76% of frames; the drawn route points the right way 97% of the time.
- Drawn route lands a median 24 px (960×540 view) from where a perfect camera pose would draw it (p75 56 px); it
  moves a median 12 px between updates. Drawn camera: median 6.6 studs, 2.5° off. Re-locks (guidance hidden while
  the position switches): ~1 per 120-frame drive.
- Recorded live sessions (`tools/replay_live.py logs/runN`, ~2,000+ frames each): guidance shown 64-66% of
  frames, 0-1 position jumps per session.
- Never jumps faster than a car can drive (0 violations).
- Speed matters: the overlay updates ~7 times/s when the Mac is otherwise idle. Heavy CPU load (other apps,
  training, benchmarks) slows updates and makes arrows lag. `--debug` shows the live update rate in the HUD.

## Training data / tools

| Step | Command |
|---|---|
| Sample poses | `python -m lt2nav.sampling 50000 2` |
| Render in Studio | `tools/capture_server.py` + `tools/studio_capture.luau` (run via Studio MCP) |
| Train | `tools/train.py --data data/renders_v3 --resume models/posenet_v1.pt --out models/bev.pt` |
| Entrance-ramp top-up (3,000 renders the main set barely covered) | `tools/make_entrance_samples.py 3000`, render to `data/renders_entr`, then `tools/train.py --data data/renders_v3 "data/renders_entr*3" --resume models/bev.pt --epochs 3 --lr 1e-4 --out models/bev_entr.pt` (selectable as "Entrance-tuned" under Model; the default "Standard" is the earlier `models/bev_v2.pt`) |
| Live recordings | `LT2_SAVE_EVERY=1 python -m lt2nav.overlay_app --debug`; `tools/replay_live.py`, `tools/live_status.py`, `tools/render_jitter.py`, `tools/eval_filter.py` |
| Hold keys in game | `tools/drive.py w:1.5 sa:0.8` (only when Roblox is frontmost) |
| Test drives | `tools/make_drives.py 20`, render with the capture server, `tools/eval_drives2.py` |
| Offline demo | `tools/demo_drive.py --drive 15` → `out/demo_drive15.jpg` |

## Tried, not used

- **3D model alignment** (`lt2nav/render3d.py`, `lt2nav/align.py`): ray-casting the maze parts from the estimated
  camera and fitting model edges to image edges. In the dark, headlit cave the rock texture gives so many edges
  that wrong poses fit as well as the true one; no gain. `tools/eval_align.py` measures it.
- **Visual odometry** (`lt2nav/vo.py`): tracking features between frames using depth from the 3D model. Accurate
  when started from the true pose, but in practice the depth comes from the estimated pose, and that error
  makes the drawn pose worse (`NavEngine(use_vo=True)`; off by default).
- The remaining error is mostly *along* the corridor (median ~6 studs vs ~2 across): turn arrows can appear a
  little early or late. Tracker motion-model settings (`tools/eval_engine.py --trk kappa=6` etc.) don't change it.

## License

MIT (see `LICENSE`). The packaged apps also contain third-party libraries under their own licenses: see
`packaging/THIRD_PARTY_NOTICES.md`.
