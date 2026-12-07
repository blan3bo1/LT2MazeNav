AR navigation arrows for the Lumber Tycoon 2 Tropics cave maze, with an optional autopilot.

> [!WARNING]
> **Early release, not thoroughly tested.** Expect bugs. The macOS version was used in-game during development;
> the Windows and Linux versions build and pass automated checks but haven't been tried against the real game yet.
>
> **Completely vibecoded.** The code was written by an AI coding assistant (Claude), directed and play-tested by
> a human but not reviewed line by line. Read it, and use it, with that in mind.

## What's new in 0.2

- **Much smaller downloads.** The app now runs its network with ONNX Runtime instead of PyTorch and does its image
  processing without OpenCV. Same model, same results, and the network runs about twice as fast on the CPU.
- The model is now an ONNX file. 0.2 downloads it once on first launch (about 85 MB), even if you used 0.1 before.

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

On first launch the app downloads its model (about 85 MB) from this page and checks its SHA-256 before using it.

## Use

Pick a destination from the menu (menu bar on macOS, tray icon on Windows / Linux) and drive into the maze: the
blue arrows show the way, using whichever maze door is open today. **F8** turns the autopilot on and off; pressing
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

No account, no analytics. The only network access is the one-time model download from this GitHub page. The app
looks at the Roblox window's picture and reads the Roblox client's log file only to tell whether you're in Lumber
Tycoon 2; nothing is saved or sent anywhere.

Not affiliated with Roblox Corporation. Use the autopilot at your own discretion.
