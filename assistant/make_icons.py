"""Writes static/icon-192.png and icon-512.png: Chad, a cartoon buff guy (square jaw, blond quiff, huge traps).
Run on the PC (needs Pillow; the phone only gets the PNGs): python -m assistant.make_icons"""
from pathlib import Path

from PIL import Image, ImageDraw

BG, SKIN, SHADE, HAIR, HAIR_D = "#2b59c3", "#f1b98a", "#d9966a", "#f6c945", "#c99a1c"
SHIRT, SHIRT_D, INK = "#e0412f", "#b52f22", "#1b1a2a"
N = 2048  # drawn big, then shrunk: smooth edges
K = N / 1000  # the drawing uses a 1000 x 1000 grid


def P(*pts):
    return [(x * K, y * K) for x, y in pts]


def draw():
    im = Image.new("RGB", (N, N), BG)
    d = ImageDraw.Draw(im)
    w = int(11 * K)  # outline width
    line = lambda pts, width=w: d.line(P(*pts), fill=INK, width=int(width), joint="curve")

    # huge shoulders (delts), a neck wider than the head and big traps, in a tight t-shirt
    for box in (((-120, 700), (300, 1120)), ((700, 700), (1120, 1120))):
        d.ellipse(P(*box), fill=SHIRT, outline=INK, width=w)
    d.polygon(P((345, 520), (655, 520), (690, 650), (860, 745), (600, 800), (400, 800), (140, 745), (310, 650)), fill=SKIN, outline=INK, width=w)
    line([(410, 600), (450, 730)], 8 * K)
    line([(590, 600), (550, 730)], 8 * K)
    d.polygon(P((40, 1000), (60, 830), (160, 755), (330, 712), (420, 768), (500, 785), (580, 768), (670, 712),
                (840, 755), (940, 830), (960, 1000)), fill=SHIRT, outline=INK, width=w)
    d.arc(P((270, 810), (505, 990)), 195, 345, fill=SHIRT_D, width=int(11 * K))  # pecs
    d.arc(P((495, 810), (730, 990)), 195, 345, fill=SHIRT_D, width=int(11 * K))
    line([(500, 850), (500, 960)], 9 * K)
    line([(175, 1000), (215, 885)], 9 * K)  # delt creases
    line([(825, 1000), (785, 885)], 9 * K)
    # ears
    for x0 in (285, 645):
        d.ellipse(P((x0, 330), (x0 + 70, 450)), fill=SKIN, outline=INK, width=w)

    # head with a big square jaw
    face = P((325, 250), (320, 480), (345, 575), (410, 628), (500, 645), (590, 628), (655, 575), (680, 480), (675, 250),
             (630, 180), (500, 150), (370, 180))
    d.polygon(face, fill=SKIN, outline=INK, width=w)
    d.polygon(P((335, 500), (350, 570), (412, 622), (500, 638), (588, 622), (650, 570), (665, 500), (600, 545),
                (500, 565), (400, 545)), fill=SHADE)  # stubble
    d.line(P((320, 480), (345, 575), (410, 628), (500, 645), (590, 628), (655, 575), (680, 480)), fill=INK, width=w,
           joint="curve")
    line([(500, 605), (500, 642)], 8 * K)  # chin cleft

    # blond quiff
    d.polygon(P((322, 330), (305, 240), (345, 160), (430, 105), (540, 95), (640, 130), (700, 200), (690, 280),
                (678, 330), (650, 250), (580, 225), (470, 235), (380, 265)), fill=HAIR, outline=INK, width=w)
    line([(420, 170), (560, 140)], 8 * K)
    line([(470, 200), (620, 175)], 8 * K)

    # thick brows, half-closed confident eyes, smirk
    d.polygon(P((365, 340), (455, 322), (460, 350), (370, 362)), fill=HAIR_D, outline=INK, width=int(6 * K))
    d.polygon(P((545, 322), (635, 334), (632, 358), (540, 350)), fill=HAIR_D, outline=INK, width=int(6 * K))
    for x0, x1 in ((378, 450), (550, 622)):
        d.ellipse(P((x0, 382), (x1, 412)), fill="white", outline=INK, width=int(7 * K))
        d.ellipse(P(((x0 + x1) / 2 - 12, 384), ((x0 + x1) / 2 + 12, 408)), fill=INK)
        d.line(P((x0 - 4, 390), (x1 + 4, 388)), fill=INK, width=int(10 * K))  # heavy lid
    line([(505, 400), (485, 475), (515, 482)], 8 * K)  # nose
    d.line(P((445, 530), (500, 538), (560, 522), (580, 505)), fill=INK, width=int(10 * K), joint="curve")  # smirk
    return im


if __name__ == "__main__":
    big = draw()
    out = Path(__file__).with_name("static")
    for n in (192, 512):
        big.resize((n, n), Image.LANCZOS).save(out / f"icon-{n}.png", optimize=True)
