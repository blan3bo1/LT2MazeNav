# LT2 Maze Nav

AR navigation arrows over the Roblox **Lumber Tycoon 2** window (macOS, Windows, Linux/X11), with a sat-nav
style HUD for **all of Lumberland**: pick a store, landmark or region (the places on the
[wiki's interactive map](https://lumber-tycoon-2.fandom.com/wiki/Map:Lumberland)), or click any spot on the map, and
it routes you along the roads (and the ferry) with turn-by-turn directions. Inside the Tropics cave maze it switches
to the maze map and routes through whichever maze door is open today, to the **Cavecrawler Cavern**, the **Fine Arts
Shop** or back out. An optional **autopilot** drives the car along the route (so far tested in the maze only).
No game memory is read: everything comes from the picture on screen.

**Position from Roblox's debug stats.** Roblox's built-in debug stats (Shift+F3, "Streaming" page; **fn+Shift+F3** on
a Mac whose top row is media keys) show your character's exact world position. The app reads it off the screen
(`lt2nav/statspanel.py`) and opens the panel itself (Shift+F3, then Shift+1 until the coordinates page) while Roblox
is the active window; turn that off under Display. **The panel has to be on screen**: without it the app has no
position and says so. Read at any display scaling (100-300 %); tested in the game on macOS only so far.

> [!WARNING]
> **Early release, not thoroughly tested.** Expect bugs. The macOS version was used in-game during development;
> the Windows and Linux versions build and pass automated checks but haven't been tried against the real game yet.
> In particular, reading your position from Roblox's debug stats has only been tested in the game on macOS: on
> Windows and Linux it may not work just yet, and without it the app can't navigate.
>
> **Completely vibecoded.** The code was written by an AI coding assistant (Claude), directed and play-tested by
> a human but not reviewed line by line. Read it, and use it, with that in mind.

**[Download the latest version →](https://github.com/lt2wiki/LT2MazeNav/releases/latest)** for macOS (Apple
silicon), Windows 10/11 or Linux (X11). Installation steps, permissions and how to check your download are on the
release page. No account, no analytics and no network access at all. Not affiliated with Roblox Corporation.

## Run the overlay (from source)

```bash
python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt     # once (map export / tools: requirements-dev.txt)
.venv/bin/pip install --no-deps windows-capture==2.0.1                    # Windows only
.venv/bin/python -m lt2nav --dest fineart      # or --dest cavern / --dest entrance / any place from the menu
```

`python -m lt2nav` starts the overlay for the OS: the Cocoa app on macOS (`lt2nav/overlay_app.py`), the Qt app on
Windows / Linux (`lt2nav/qt_app.py`; `LT2_UI=qt` runs it on macOS too, for testing). Both share `lt2nav/worker.py`;
the OS-specific capture / keyboard code is in `lt2nav/backends/` (`mac.py`, `win.py`, `x11.py`).

- The menu (menu bar item **LT2 Nav** on macOS, tray icon elsewhere) switches the destination (the maze places, then
  the wiki's places by category: Shops, Regions, Caves, Landforms, Structures, Oddities, People), opens the map, turns
  the autopilot on/off, sets display options, pauses, or quits.
- **HUD** (`lt2nav/hud.py`, drawn by both front ends): turn-by-turn box ("Turn left · 60 studs", "Take the ferry",
  `lt2nav/directions.py`, announced only where there's a choice of way), minimap with zoom buttons (heading-up, or
  the whole map north-up), and a big map (click the minimap; scroll or pinch to zoom, drag to move, smaller places named as you zoom in)
  where clicking a spot sets a waypoint and clicking a dot picks a destination; click the maze outline for the maze
  map, "◂ Lumberland" to go back. Outside the cave the map is the wiki's map of Lumberland; inside it, the maze. The HUD
  sits top right by default (the debug stats fill both bottom corners); it can go in any corner and be made
  see-through (Display > Map position / Map opacity). Arrows, minimap and directions can each be turned off; settings are kept in
  `settings.json` in the per-user folder.
- The overlay only shows while Roblox is the front app. The arrows are click-through; the HUD window takes clicks
  without taking focus from Roblox (a non-activating panel on macOS, `WS_EX_NOACTIVATE` on Windows, no input focus
  on X11), so the game keeps the keyboard.
- **Screen sharing / streams.** The overlay is visible to Discord / OBS by default (Display > Visible in screen
  sharing). The app's own capture reads only the Roblox window's picture (Quartz on macOS, Windows Graphics Capture
  via `windows-capture` on Windows, XGetImage of the window on Linux), so the overlay never ends up in the frames
  the app reads. Turning visibility off hides the overlay from all capture (on Windows this also switches the
  app back to a screen copy with the overlay excluded).
- `--door N` overrides today's door slot (0-7) if the in-game schedule ever differs.
- First launch: macOS may need **Screen Recording** permission for the terminal/Python.
- Outside an LT2 server (menus, other games) it shows "Waiting for Lumber Tycoon 2…": it reads the Roblox client
  log (places 13822889 and 581154537) to know when you've joined (`lt2nav/gamestate.py`).

**Where files go.** Read-only data comes from the checkout / app bundle; caches and logs go to a
per-user folder in packaged builds (`lt2nav/paths.py`; the checkout folder when run from source).

## Releases

Downloads are this repo's GitHub releases.

1. `git tag v0.1.0 && git push origin v0.1.0`. GitHub Actions (`.github/workflows/build.yml`) builds macOS (arm64),
   Windows and Linux with PyInstaller (`packaging/lt2nav.spec`), runs each build's `--selftest`, and attaches the
   archives with SHA-256 checksums and keyless Sigstore signatures.
2. `tools/release.sh v0.1.0` downloads those and creates a **draft** release with
   `SHA256SUMS.txt` and the notes from `packaging/RELEASE_NOTES.md`. Review it, then publish.
No paid signing: the macOS app is ad-hoc signed (users click "Open Anyway" once) and the Windows exe is unsigned
(SmartScreen "Run anyway"); the release notes walk users through both.

## Autopilot

Press **F8** (or LT2 Nav → Autopilot) while the blue route is showing. It presses W/A/S/D in the Roblox window:
- steers toward the route ~12-24 studs ahead, slows for bends, reverses to turn around if the route is behind,
  backs up if it stops making progress;
- learns how hard your car accelerates while driving (in LT2 that depends on the framerate), so it holds a
  steady ~16 studs/s on any machine;
- steers by the car's travel heading from the exact positions, so it doesn't need the arrows to be showing;
- if the position drops out (debug stats closed) it coasts for a second, then stops and waits; it stops when
  Roblox isn't the front app, and switches itself off on arrival;
- **pressing W, A, S, D, an arrow key or space yourself takes over** (switches it off). F8 again resumes.

macOS needs **Accessibility** permission for the app that runs the command (System Settings → Privacy &
Security → Accessibility), both to press keys and to notice F8 / your take-over keys.
Tested in a simulator (`tools/sim_autopilot.py`, positions at 12 Hz with 0.1 s delay); the earlier version also
drove the live game from the maze entrance to the Fine Arts Shop. Keep a hand near the keyboard anyway.

## How it works

1. **Position** (`lt2nav/statspanel.py`): the debug stats' Streaming page is found by matching its label, its text
   size measured from the repeat of the characters (so any display scaling works), and the coordinates read with
   glyph templates of Roblox's font. The travel heading and speed come from successive positions.
2. **Camera** (`lt2nav/vehcam.py`): Lumber Tycoon 2's cars are driven from a `VehicleSeat` and the game has no camera
   scripts of its own, so players see Roblox's standard vehicle camera (`PlayerModule/CameraModule/VehicleCamera`,
   shipped with the Roblox app). It sits behind the car's centre, follows the car's heading through a stiff spring,
   looks down 18° below the car's slope, and pulls in when a wall is in the way. The app copies that: the car's
   heading comes from its positions (turned round while it reverses: a car doesn't turn on the spot, and it only
   reverses with S held), walls are ray-cast in a 3D model of the map built from the place's parts
   (`data/world_parts.json`, `lt2nav/render3d.py`), and the one thing it can't see, the scroll zoom, is a setting
   (Display > Camera distance). No image analysis. Dragging the camera round yourself puts the arrows off until
   Roblox swings it back behind the car (within a couple of seconds of driving).
3. **Routing** (`lt2nav/worldroute.py`, `lt2nav/router.py`): outside the cave, a graph of the map's road parts, the
   bridge and the ferry crossing (start and destination join the nearest road); inside it, shortest drivable routes
   for each of the 8 door slots, precomputed from the place's parts (`lt2nav/voxel.py`, `navgraph.py`). A route
   into or out of the maze joins the two at the maze entrance. Door schedule: `lt2nav/world.py`.
4. **Stabilisation** (`lt2nav/stabilize.py`): the route is one fixed world-space line that is only re-planned when
   you leave it; the ribbon is redrawn at display rate from the camera pose extrapolated between fits; guidance
   turns on/off with hysteresis and fades in.
5. **AR drawing** (`lt2nav/ar.py`): the next ~140 studs of route are projected with the camera into a blue ribbon
   with chevrons and a turn sign; hidden where walls block the view.

Door slot 5 has no cavern route in the map data (Blockade5 is missing); Fine Arts is reachable every day.

## Map data / tools

| Step | Command |
|---|---|
| Export the place's parts, stores and regions (in Studio, via the Studio MCP) | `tools/export_world.luau`, then `tools/build_world.py <export folder>` → `data/world_*.json`, ground and road graph |
| World map picture + places | `tools/georef_wikimap.py <MapLumberland2025.png>` (the wiki's map, lined up with the exported water) and `tools/wiki_markers.json` (the interactive map's markers) → `data/worldmap.jpg`, `data/world_places.json` |
| Debug-stats font | `tools/make_statsfont.py` |
| Live recordings | `tools/live_status.py`, `tools/render_jitter.py` |
| Hold keys in game | `tools/drive.py w:1.5 sa:0.8` (only when Roblox is frontmost) |

Up to 0.3 the app guessed the position and camera from the picture with a neural network (ResNet34 trained on
Studio renders, run with ONNX Runtime). With the exact position from the debug stats, that's no longer needed; the
network, its training tools and the 85 MB model download are gone. They're in the git history (tag `v0.3.1`).

## License

MIT (see `LICENSE`). The packaged apps also contain third-party libraries under their own licenses: see
`packaging/THIRD_PARTY_NOTICES.md`. The map of Lumberland and its place names come from the
[Lumber Tycoon 2 Wiki](https://lumber-tycoon-2.fandom.com/wiki/Map:Lumberland) (CC BY-SA 3.0).
