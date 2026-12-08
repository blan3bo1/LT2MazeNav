AR navigation and a sat-nav style map for Lumber Tycoon 2: all of Lumberland on the roads, and the Tropics cave
maze, with an optional autopilot.

> [!WARNING]
> **Early release, not thoroughly tested.** Expect bugs. The macOS version was used in-game during development;
> the Windows and Linux versions build and pass automated checks but haven't been tried against the real game yet.
> In particular, reading your position from Roblox's debug stats has only been tested in the game on macOS. From
> 0.4 on the app needs it: without the debug stats on screen it can't navigate.
>
> **Completely vibecoded.** The code was written by an AI coding assistant (Claude), directed and play-tested by
> a human but not reviewed line by line. Read it, and use it, with that in mind.

## What's new in 0.4

- **All of Lumberland.** The map now covers the whole island, using the
  [Lumber Tycoon 2 Wiki's map](https://lumber-tycoon-2.fandom.com/wiki/Map:Lumberland). Pick any store, landmark,
  region or cave from the wiki's interactive map (menu > Destination, by category), or click anywhere on the big
  map. Routes follow the roads, with turn-by-turn directions and "Take the ferry" where it's needed. The map
  switches to the maze map when you drive into the cave, and routes into and out of the maze join up at the
  entrance.
- **Big map you can zoom and move.** Scroll or pinch to zoom, drag to move, or use the + / − buttons. Smaller
  places (caves, landforms, oddities) are named as you zoom in. Click the maze outline on the Lumberland map to
  open the maze map, and "◂ Lumberland" to go back.
- **No more AI model.** The position comes straight from Roblox's debug stats (Shift+F3), and the camera is worked
  out the way Roblox places it: behind your car, following its heading. If the arrows sit too near or too far,
  match Display > Camera distance to how far you've scrolled out. The app no longer downloads an
  85 MB network or runs one: the download is much smaller and the app never goes online at all. **The debug stats must be on screen** (the app opens them for you). Without them
  you get a message instead of a guess.
- **Movable, see-through HUD.** The map and directions now sit top right (clear of the debug stats); Display > Map position moves them to any corner, and
  Display > Map opacity makes them see-through, so the debug stats behind them stay readable.
- The Model menu is gone (there's no model to pick).

## What's new in 0.3.2

- **Coordinates work in the downloaded app.** In 0.3.1 the downloadable builds left out parts of SciPy that the
  coordinate reader needs, so it crashed as soon as it looked for Roblox's debug stats, and the app never got past
  opening them. Running from source wasn't affected. The builds now include them, and the release self-test reads a
  recorded stats panel at text sizes from 100 to 300 %, so this can't slip through again. Thanks to
  @callmenazab-dot for finding and fixing it (#1).

## What's new in 0.3.1

- **Debug-stats coordinates at any display scaling.** 0.3.0 only found Roblox's stats panel at the text sizes of a
  Mac screen, so on Windows with display scaling at 125, 150 or 175 % (the default on many laptops) the coordinates
  were never read, and the automatic Shift+F3 opened the stats and then closed them again. The app now measures the
  panel's text size from the picture, so any scaling from 100 to 300 % works, and it copes better with how Windows
  draws the text. Tested with real and simulated panels at those sizes; still waiting on a real Windows test.

## What's new in 0.3

- **Exact position from Roblox's debug stats.** Roblox's built-in stats panel (Shift+F3, "Streaming" page) shows
  your character's exact world position. The app reads it off the screen and uses it instead of guessing the
  position from the picture: no more wobbling arrows, wrong places or "Localizing…" while the panel is up. The app
  opens it for you (Shift+F3, then Shift+1 until the coordinates show) when Roblox is the active window; turn that
  off under Display if you'd rather open it yourself. On a Mac keyboard where the top row is media keys, opening
  it by hand is **fn+Shift+F3**. Nothing is read from the game's memory: it's the same screen capture as before.
  **Only tested on macOS so far.**
- **Click to navigate.** Click the minimap to open the big map, then click any drivable spot to set a waypoint
  (or a dot to pick a destination). Clear it from the map or the menu.
- **Turn-by-turn directions** above the minimap ("Turn left · 60 studs"), announced at junctions.
- **Minimap zoom buttons**: three heading-up zoom levels plus the whole maze.
- **Display options**: arrows, minimap and directions can each be turned on or off.
- **Clicking the HUD never takes focus from Roblox**, so the game keeps the keyboard (and the autopilot keeps
  driving).
- **Visible on streams.** On Windows the overlay used to be hidden from screen capture, so it didn't show on
  Discord or OBS streams. It's now visible by default (Display > Visible in screen sharing / streams); the app now
  reads only the Roblox window's own picture (Windows Graphics Capture), so the overlay can't confuse it. On
  Windows 10 a yellow border may appear around the Roblox window while capturing (Windows 11 can hide it).

## Downloads

| System | File |
|---|---|
| macOS 12.3+ on Apple silicon (M1 or newer) | `LT2MazeNav-{{VERSION}}-macOS-arm64.dmg` |
| Windows 10 (version 2004 or newer) / 11, 64-bit | `LT2MazeNav-{{VERSION}}-Windows-x64.zip` |
| Linux x64, X11 session | `LT2MazeNav-{{VERSION}}-Linux-x64.tar.xz` |

Intel Macs aren't supported (the machine-learning library no longer ships for them).

## First launch

**macOS.** Open the `.dmg` and drag **LT2 Maze Nav** onto Applications. The app isn't notarized by Apple, so the first time macOS
says it can't verify it: open **System Settings → Privacy & Security**, scroll down and click **Open Anyway**.
Then allow **Screen Recording** (needed to see the game) and, if you want the autopilot, **Accessibility**.
After updating to a new version, macOS may ask for these permissions again.

**Windows.** Extract the whole zip (don't run it from inside the zip) and start `LT2MazeNav.exe` in the extracted
folder. The app isn't code-signed, so SmartScreen may say "Windows protected your PC": click **More info → Run
anyway**. Play Roblox in a window or in its default (borderless) full screen. The app's menu is the tray icon.

**Linux.** `tar -xJf LT2MazeNav-{{VERSION}}-Linux-x64.tar.xz` and run `LT2MazeNav/LT2MazeNav`. Needs an **X11**
session (Wayland doesn't allow overlays over other apps) with a compositing desktop, and Roblox through Sober.

## Use

Pick a destination from the menu (menu bar on macOS, tray icon on Windows / Linux), or click the minimap and then
a spot on the big map, and drive. Keep Roblox's debug stats on screen (the app opens them: Shift+F3, Streaming page).
The directions and map guide you along the roads; in the maze the blue arrows show the way through whichever maze
door is open today. **F8** turns the autopilot on and off; pressing
W, A, S, D, an arrow key or space yourself takes back control.

## Check your download

`SHA256SUMS.txt` lists each file's SHA-256:
- macOS / Linux: `shasum -a 256 -c SHA256SUMS.txt --ignore-missing`
- Windows (PowerShell): `Get-FileHash .\LT2MazeNav-{{VERSION}}-Windows-x64.zip` and compare.

Each archive also has a Sigstore signature (`.sigstore.json`) made by the GitHub Actions build. With
[cosign](https://docs.sigstore.dev/cosign/system_config/installation/) you can check a file came from that build:

```
cosign verify-blob <file> --bundle <file>.sigstore.json \
  --certificate-identity-regexp '^https://github.com/lt2wiki/LT2MazeNav/' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
```

## Privacy

No account, no analytics, no network access. The app
looks at the Roblox window's picture and reads the Roblox client's log file only to tell whether you're in Lumber
Tycoon 2; nothing is saved or sent anywhere.

Not affiliated with Roblox Corporation. Use the autopilot at your own discretion.
