"""Render recorded runs to MP4: game (left), live NEAT network (right), fitness/topology chart (bottom).
Every recorded frame is drawn — no skipping.
Usage: python render.py runs/skygap [--only final|evolution]
"""
import argparse, glob, gzip, json, math, os, subprocess
from PIL import Image, ImageDraw, ImageFont
from games import W, H, FLOOR, HOOP, RIM, FPS

CW, CH = 1600, 900
BG, INK, DIM = (14, 15, 20), (236, 236, 240), (120, 124, 140)
POS, NEG = (255, 176, 46), (64, 160, 255)


def font(sz):
    for p in ("/System/Library/Fonts/SFNSMono.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
              "/System/Library/Fonts/Menlo.ttc"):
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


F_S, F_M, F_L = font(16), font(22), font(40)


def lerp(c1, c2, t):
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


def draw_skygap(d, s, ox, oy):
    d.rectangle([ox, oy, ox + W, oy + H], fill=(22, 28, 44))
    for i in range(0, W, 48):  # far skyline
        hgt = 40 + (i * 37 % 90)
        d.rectangle([ox + i, oy + H - 40 - hgt, ox + i + 40, oy + H - 40], fill=(30, 38, 60))
    for x, c, g in s["pipes"]:
        x0, x1 = ox + x - 40, ox + x + 40
        top, bot = max(0, c - g / 2), min(H - 40, c + g / 2)
        d.rectangle([x0, oy, x1, oy + top], fill=(46, 196, 130))
        if bot < H - 40:
            d.rectangle([x0, oy + bot, x1, oy + H - 40], fill=(46, 196, 130))
        d.rectangle([x0 - 6, oy + c - g / 2 - 18, x1 + 6, oy + c - g / 2], fill=(70, 220, 150))
        d.rectangle([x0 - 6, oy + c + g / 2, x1 + 6, oy + c + g / 2 + 18], fill=(70, 220, 150))
    d.rectangle([ox, oy + H - 40, ox + W, oy + H], fill=(60, 44, 34))
    bx, by = ox + s["x"], oy + s["y"]
    ang = max(-0.5, min(1.2, s["vy"] / 10))
    d.ellipse([bx - 17, by - 14, bx + 17, by + 14], fill=(255, 208, 64) if not s["dead"] else (200, 80, 80))
    d.ellipse([bx + 4, by - 9, bx + 12, by - 1], fill=(255, 255, 255))
    d.polygon([(bx + 14, by + 2), (bx + 28, by + 6 + ang * 4), (bx + 14, by + 9)], fill=(255, 120, 40))
    d.text((ox + W / 2, oy + 50), str(s["score"]), font=F_L, fill=INK, anchor="mm")


def draw_dunk(d, s, ox, oy, side):
    d.rectangle([ox, oy, ox + W, oy + H], fill=(30, 26, 40))
    d.rectangle([ox, oy + FLOOR + 30, ox + W, oy + H], fill=(176, 116, 64))
    for k, (hx, hy) in HOOP.items():
        sgn = 1 if k == 0 else -1
        bb = hx + (RIM + 14) * sgn
        d.rectangle([ox + bb - 4, oy + hy - 90, ox + bb + 4, oy + hy + 10], fill=(230, 230, 235))
        d.line([ox + bb, oy + hy + 10, ox + bb, oy + FLOOR + 30], fill=(90, 90, 100), width=6)
        d.line([ox + hx - RIM, oy + hy, ox + hx + RIM, oy + hy], fill=(255, 90, 40), width=5)
        for j in range(5):
            t = j / 4
            d.line([ox + hx - RIM + 2 * RIM * t, oy + hy, ox + hx - RIM * 0.6 + 1.2 * RIM * t, oy + hy + 36], fill=(220, 220, 220))
    cols = [(255, 92, 92), (90, 150, 255)]
    for i, p in enumerate(s["players"]):
        c = cols[i]
        x, y, h, t = ox + p["x"], oy + p["y"], p["h"], p["tilt"]
        sx, sy = ox + p["sh"][0], oy + p["sh"][1]
        hx, hy = ox + p["hand"][0], oy + p["hand"][1]
        d.line([x, y, sx, sy], fill=c, width=14)
        d.line([x, y, x - 12, y + 28], fill=c, width=9)
        d.line([x, y, x + 12, y + 28], fill=c, width=9)
        d.line([sx, sy, hx, hy], fill=c, width=8)
        nx, ny = sx + math.sin(t) * h * 0.28, sy - math.cos(t) * h * 0.28
        d.ellipse([nx - 15, ny - 15, nx + 15, ny + 15], fill=(250, 220, 190))
        tag = "AI" if i == side else "BOT"
        d.text((nx, ny - 34), tag, font=F_S, fill=c, anchor="mm")
    bx, by, br = s["ball"]
    d.ellipse([ox + bx - br, oy + by - br, ox + bx + br, oy + by + br], fill=(240, 120, 30), outline=(40, 20, 10), width=2)
    sc = s["scores"]
    d.text((ox + W / 2, oy + 44), f"{sc[0]}  :  {sc[1]}", font=F_L, fill=INK, anchor="mm")


def layout(graph, x0, y0, w, h):
    ins, outs, hid = graph["inputs"], graph["outputs"], graph["hidden"]
    depth = {int(k): v for k, v in graph["depth"].items()}
    maxd = max([depth.get(n, 1) for n in hid] + [1]) + 1
    pos = {}
    for i, n in enumerate(ins):
        pos[n] = (x0 + 30, y0 + 30 + (h - 60) * (i + 0.5) / len(ins))
    cols = {}
    for n in hid:
        cols.setdefault(max(1, depth.get(n, 1)), []).append(n)
    for dlev, ns in cols.items():
        for j, n in enumerate(ns):
            pos[n] = (x0 + 30 + (w - 60) * dlev / maxd, y0 + 30 + (h - 60) * (j + 0.5) / len(ns))
    for i, n in enumerate(outs):
        pos[n] = (x0 + w - 30, y0 + h / 2)
    return pos


def draw_net(d, graph, keys, acts, x0, y0, w, h, labels):
    d.rectangle([x0, y0, x0 + w, y0 + h], fill=(20, 21, 28))
    pos = layout(graph, x0, y0, w, h)
    val = dict(zip(keys, acts))
    for a, b, wt in graph["conns"]:
        if a not in pos or b not in pos:
            continue
        signal = abs(val.get(a, 0.0)) * min(1.0, abs(wt) / 2)
        base = POS if wt > 0 else NEG
        c = lerp((40, 42, 52), base, 0.25 + 0.75 * min(1.0, signal))
        d.line([pos[a], pos[b]], fill=c, width=max(1, min(6, int(abs(wt) * 1.6))))
    for n, (x, y) in pos.items():
        v = val.get(n, 0.0)
        r = 9 if n in graph["inputs"] else 12
        fill = lerp((50, 52, 64), POS if v > 0 else NEG, min(1.0, abs(v)))
        d.ellipse([x - r, y - r, x + r, y + r], fill=fill, outline=(200, 200, 210))
    for i, n in enumerate(graph["inputs"]):
        if i < len(labels):
            d.text((pos[n][0] + 14, pos[n][1]), labels[i], font=F_S, fill=DIM, anchor="lm")
    d.text((x0 + 16, y0 + 12), f"{len(graph['hidden'])} hidden nodes · {len(graph['conns'])} connections",
           font=F_S, fill=INK)


def draw_chart(d, hist, upto, x0, y0, w, h):
    d.rectangle([x0, y0, x0 + w, y0 + h], fill=(18, 19, 25))
    pts = [e for e in hist if e["gen"] <= upto]
    if len(pts) < 2:
        return
    n = max(len(hist), 2)
    lo = min(min(e["median"] for e in hist), 0)
    hi = max(e["best"] for e in hist) or 1
    def P(i, v): return (x0 + 50 + (w - 70) * i / (n - 1), y0 + h - 22 - (h - 44) * (v - lo) / (hi - lo + 1e-9))
    d.line([P(i, e["median"]) for i, e in enumerate(pts)], fill=DIM, width=2)
    d.line([P(i, e["best"]) for i, e in enumerate(pts)], fill=POS, width=3)
    mx = max(e["conns"] for e in hist) or 1
    d.line([(P(i, 0)[0], y0 + h - 22 - (h - 44) * e["conns"] / mx) for i, e in enumerate(pts)], fill=NEG, width=2)
    d.text((x0 + 12, y0 + 8), "best fitness", font=F_S, fill=POS)
    d.text((x0 + 150, y0 + 8), "median", font=F_S, fill=DIM)
    d.text((x0 + 240, y0 + 8), "connections", font=F_S, fill=NEG)


LABELS = {"skygap": ["vel y", "gap Δy", "pipe Δx", "next gap Δy", "gap size", "height"],
          "dunkduel": ["x", "height", "vx", "vy", "tilt", "arm", "grounded", "has ball", "ball Δx", "ball Δy",
                       "ball vx", "ball vy", "opp Δx", "opp Δy", "hoop Δx", "hoop Δy"]}


def render(files, hist, game, out, title):
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{CW}x{CH}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                           "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    total = 0
    for fpath in files:
        rec = json.load(gzip.open(fpath, "rt"))
        gen, graph = rec["gen"], rec["graph"]
        for k, fr in enumerate(rec["frames"]):
            im = Image.new("RGB", (CW, CH), BG)
            d = ImageDraw.Draw(im)
            gi = Image.new("RGB", (W, H), BG)
            gd = ImageDraw.Draw(gi)
            if game == "skygap":
                draw_skygap(gd, fr["s"], 0, 0)
            else:
                draw_dunk(gd, fr["s"], 0, 0, fr.get("side", 0))
            im.paste(gi, (24, 24))
            draw_net(d, graph, rec["keys"], fr["a"], 1000, 24, 576, 540, LABELS[game])
            draw_chart(d, hist, gen, 24, 590, 1552, 230)
            label = "FINAL CHAMPION" if gen == 99_999 else f"GENERATION {gen}"
            d.text((24, 840), f"{title} · {label}", font=F_M, fill=INK)
            d.text((24, 870), f"fitness {rec['fitness']:.1f} · t {fr['s']['t'] / FPS:5.1f}s · button {'DOWN' if fr['p'] else 'up'}",
                   font=F_S, fill=DIM)
            ff.stdin.write(im.tobytes())
            total += 1
        print(f"{os.path.basename(fpath)}: {len(rec['frames'])} frames", flush=True)
    ff.stdin.close(); ff.wait()
    print(f"{out}: {total} frames, {total / FPS / 60:.1f} min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    hist = json.load(open(f"{a.run}/history.json"))
    gens = sorted(glob.glob(f"{a.run}/frames/gen*.json.gz"))
    first = json.load(gzip.open(gens[0], "rt"))["frames"][0]["s"]
    game = "skygap" if "pipes" in first else "dunkduel"
    title = "DUNK DUEL" if game == "dunkduel" else "SKY GAP"
    if a.only != "final":
        render(gens, hist, game, f"{a.run}/evolution.mp4", title)
    if a.only != "evolution" and os.path.exists(f"{a.run}/frames/final.json.gz"):
        render([f"{a.run}/frames/final.json.gz"], hist, game, f"{a.run}/final.mp4", title)


if __name__ == "__main__":
    main()
