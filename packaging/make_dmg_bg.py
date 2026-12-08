"""Generate a simple DMG background PNG (no external deps)."""
import struct, zlib, sys

W, H = 660, 400
out = sys.argv[1] if len(sys.argv) > 1 else 'dmg_bg.png'

def px(x, y):
    # dark navy gradient with subtle radial glow
    t = y / (H - 1)
    r = int(18 + (30 - 18) * (1 - t))
    g = int(28 + (52 - 28) * (1 - t))
    b = int(46 + (86 - 46) * (1 - t))
    # soft center glow
    dx = (x - W * 0.5) / (W * 0.5)
    dy = (y - H * 0.45) / (H * 0.5)
    d = (dx*dx + dy*dy) ** 0.5
    glow = max(0.0, 1.0 - d)
    r = min(255, int(r + 18 * glow))
    g = min(255, int(g + 40 * glow))
    b = min(255, int(b + 70 * glow))
    # arrow area hint (subtle)
    if 250 < x < 410 and 175 < y < 235:
        dd = abs(y - 205) / 30
        a = max(0.0, 0.12 * (1 - dd))
        r = min(255, int(r + 120*a))
        g = min(255, int(g + 170*a))
        b = min(255, int(b + 220*a))
    return r, g, b, 255

def chunk(t, data):
    c = struct.pack('>I', len(data)) + t + data + struct.pack('>I', zlib.crc32(t + data) & 0xffffffff)
    return c

raw = bytearray()
for y in range(H):
    raw.append(0)  # filter none
    for x in range(W):
        raw.extend(px(x,y))

with open(out, 'wb') as f:
    f.write(b'\x89PNG\r\n\x1a\n')
    f.write(chunk(b'IHDR', struct.pack('>IIBBBBB', W, H, 8, 6, 0, 0, 0)))
    # add a text hint as iTXt not necessary; keep simple
    f.write(chunk(b'IDAT', zlib.compress(bytes(raw), 9)))
    f.write(chunk(b'IEND', b''))
print(out)
