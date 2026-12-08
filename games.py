"""Two original arcade games, headless and deterministic per seed.

SkyGap   – one button flaps a bird through scrolling gaps. Gaps shrink and speed rises.
DunkDuel – one-button physics basketball. Holding the button jumps and swings the arm;
           releasing while holding the ball throws it. Every match randomises gravity,
           player height and ball size.
Both expose: reset() -> obs, step(press: bool) -> (obs, done), score, snapshot() for rendering.
"""
import math
import random

W, H = 960, 540
FPS = 30


def _climb_table(n=120):
    """Max height gained after k frames of optimal flapping (SkyGap physics)."""
    y = vy = 0.0
    out = []
    for _ in range(n):
        if vy > -2:
            vy = -8.6
        vy = min(vy + 0.62, 13)
        y -= vy
        out.append(max(0.0, y))
    return out


CLIMB = _climb_table()


class SkyGap:
    name = "skygap"
    n_inputs = 6

    def __init__(self, seed=0, max_seconds=180):
        self.rng = random.Random(seed)
        self.max_frames = max_seconds * FPS
        self.reset()

    def reset(self):
        self.y, self.vy, self.t, self.score, self.dead = H / 2, 0.0, 0, 0, False
        self.x = 220
        self.pipes = []
        self.next_x = W + 60
        while len(self.pipes) < 4:
            self._spawn()
        return self.obs()

    @property
    def speed(self):
        return 5.0 + min(self.score, 120) * 0.035

    @property
    def gap(self):
        return max(118, 190 - self.score * 0.8)

    def _spawn(self):
        # Every sequence is clearable: spacing scales with speed (constant time between pipes) and the
        # next gap centre is kept within what a perfectly flapping bird can climb in that time.
        last = self.pipes[-1]["c"] if self.pipes else H / 2
        spacing = self.rng.uniform(250, 330) * self.speed / 5.0
        frames = int((spacing - 112) / self.speed)
        reach = min(170, 0.75 * CLIMB[min(frames, len(CLIMB) - 1)] + (self.gap - 40) / 2)
        c = min(H - 110, max(110, last + self.rng.uniform(-reach, reach)))
        self.pipes.append({"x": self.next_x, "c": c, "g": self.gap, "passed": False})
        self.next_x += spacing

    def obs(self):
        ahead = [p for p in self.pipes if p["x"] + 40 > self.x - 16][:2]
        p0, p1 = ahead[0], ahead[1]
        return [self.vy / 12, (p0["c"] - self.y) / H, (p0["x"] - self.x) / W,
                (p1["c"] - self.y) / H, p0["g"] / 200, (self.y - H / 2) / H]

    def step(self, press):
        if press and self.vy > -2:
            self.vy = -8.6
        self.vy = min(self.vy + 0.62, 13)
        self.y += self.vy
        self.next_x -= self.speed
        for p in self.pipes:
            p["x"] -= self.speed
            if not p["passed"] and p["x"] + 40 < self.x:
                p["passed"] = True
                self.score += 1
            if p["x"] - 40 < self.x + 16 and p["x"] + 40 > self.x - 16 and abs(self.y - p["c"]) > p["g"] / 2 - 16:
                self.dead = True
        self.pipes = [p for p in self.pipes if p["x"] > -60]
        while len(self.pipes) < 4:
            self._spawn()
        if self.y < 16 or self.y > H - 40:
            self.dead = True
        self.t += 1
        return self.obs(), self.dead or self.t >= self.max_frames

    def snapshot(self):
        return {"y": self.y, "vy": self.vy, "x": self.x, "score": self.score, "t": self.t,
                "pipes": [(p["x"], p["c"], p["g"]) for p in self.pipes], "dead": self.dead}


# ---------------------------------------------------------------- DunkDuel
FLOOR = H - 60
HOOP = {0: (W - 90, 205), 1: (90, 205)}  # player 0 shoots right, player 1 shoots left
RIM = 34


class Player:
    def __init__(self, side, height):
        self.side, self.h = side, height
        self.x = W * (0.35 if side == 0 else 0.65)
        self.y, self.vx, self.vy = FLOOR, 0.0, 0.0
        self.tilt, self.vtilt, self.arm, self.press = 0.0, 0.0, -0.4, False

    @property
    def dir(self):
        return 1 if self.side == 0 else -1

    def shoulder(self):
        return (self.x + math.sin(self.tilt) * self.h * 0.8, self.y - math.cos(self.tilt) * self.h * 0.8)

    def hand(self):
        sx, sy = self.shoulder()
        a = self.tilt + self.arm * self.dir
        return (sx + math.sin(a) * self.h * 0.55 * self.dir, sy + math.cos(a) * self.h * 0.55)


class DunkDuel:
    name = "dunkduel"
    n_inputs = 16

    def __init__(self, seed=0, max_seconds=45, first_to=5):
        self.rng = random.Random(seed)
        self.max_frames, self.first_to = max_seconds * FPS, first_to
        self.reset()

    def reset(self):
        r = self.rng
        self.g = r.uniform(0.42, 0.62)
        self.ball_r = r.uniform(13, 21)
        self.hgt = r.uniform(62, 92)
        self.scores, self.t, self.touches, self.shots = [0, 0], 0, [0, 0], [0.0, 0.0]
        self._serve(r.randint(0, 1))
        return self.obs(0)

    def _serve(self, toward):
        self.p = [Player(0, self.hgt), Player(1, self.hgt)]
        self.bx, self.by = W / 2 + self.rng.uniform(-30, 30), 120.0
        self.bvx, self.bvy, self.holder, self.cool = (1.5 if toward == 0 else -1.5) * 0, 0.0, None, 0

    def obs(self, i):
        me, op = self.p[i], self.p[1 - i]
        d = me.dir
        hx, hy = HOOP[i]
        hand = me.hand()
        return [(me.x - W / 2) * d / W, (FLOOR - me.y) / H, me.vx * d / 8, me.vy / 12, me.tilt * d, me.arm,
                1.0 if me.y >= FLOOR - 0.5 else 0.0, 1.0 if self.holder == i else (-1.0 if self.holder == 1 - i else 0.0),
                (self.bx - hand[0]) * d / W, (self.by - hand[1]) / H, self.bvx * d / 12, self.bvy / 12,
                (op.x - me.x) * d / W, (op.y - me.y) / H, (hx - hand[0]) * d / W, (hy - hand[1]) / H]

    def step(self, presses):
        r = self.rng
        for i, (pl, pr) in enumerate(zip(self.p, presses)):
            grounded = pl.y >= FLOOR - 0.5
            if pr and grounded:  # holding = repeated hops, lunging along the body tilt
                pl.vy = -10.5 - r.uniform(0, 1.5)
                pl.vx = pl.dir * 3.2 + math.sin(pl.tilt) * 6
                pl.vtilt += pl.dir * r.uniform(0.05, 0.12)
            pl.arm += (0.22 if pr else -0.16)
            pl.arm = max(-0.6, min(3.1, pl.arm))
            if self.holder == i and pl.press and not pr and self.cool <= 0:  # release -> throw
                hx, hy = HOOP[i]
                dx, dy = hx - self.bx, (hy - 40) - self.by
                T = max(16.0, min(46.0, math.hypot(dx, dy) / 10))
                e = pl.arm - 2.0 + pl.tilt * pl.dir * 0.8  # timing + body lean decide accuracy
                self.holder, self.cool = None, 10
                self.bvx = dx / T * (1 + 0.22 * e) + pl.vx * 0.25 + r.gauss(0, 0.35)
                self.bvy = (dy - 0.5 * self.g * T * T) / T + 2.2 * e + r.gauss(0, 0.35)
                self.shots[i] += 1
            pl.press = pr
            # body physics: wobbly spring around upright
            pl.vtilt += -0.035 * pl.tilt + r.uniform(-0.006, 0.006) - (pl.vx * 0.004 if not grounded else 0)
            pl.vtilt *= 0.95
            pl.tilt = max(-1.3, min(1.3, pl.tilt + pl.vtilt))
            pl.vy += self.g
            pl.x += pl.vx
            pl.y += pl.vy
            if pl.y >= FLOOR:
                pl.y, pl.vy, pl.vx = FLOOR, 0.0, pl.vx * 0.6
            if pl.x < 30 or pl.x > W - 30:
                pl.x, pl.vx = max(30, min(W - 30, pl.x)), -pl.vx * 0.4
        a, b = self.p
        if abs(a.x - b.x) < 30 and abs(a.y - b.y) < a.h:  # bodies bump
            push = (30 - abs(a.x - b.x)) / 2 * (1 if a.x < b.x else -1)
            a.x -= push; b.x += push
            a.vtilt -= 0.03 * a.dir; b.vtilt -= 0.03 * b.dir
        self.cool -= 1
        scored = None
        if self.holder is not None:
            self.bx, self.by = self.p[self.holder].hand()
            self.bvx, self.bvy = self.p[self.holder].vx, self.p[self.holder].vy
            other = self.p[1 - self.holder].hand()  # steal
            if math.dist(other, (self.bx, self.by)) < self.ball_r + 8 and r.random() < 0.08:
                self.holder = 1 - self.holder
                self.touches[self.holder] += 1
        else:
            py = self.by
            self.bvy += self.g
            self.bx += self.bvx
            self.by += self.bvy
            if self.by > FLOOR + 30 - self.ball_r:
                self.by, self.bvy, self.bvx = FLOOR + 30 - self.ball_r, -self.bvy * 0.72, self.bvx * 0.9
            if self.by < self.ball_r:
                self.by, self.bvy = self.ball_r, abs(self.bvy) * 0.6
            if self.bx < self.ball_r or self.bx > W - self.ball_r:
                self.bx, self.bvx = max(self.ball_r, min(W - self.ball_r, self.bx)), -self.bvx * 0.8
            for s, (hx, hy) in HOOP.items():
                for ex in (hx - RIM, hx + RIM):  # rim edges bounce
                    dx, dy = self.bx - ex, self.by - hy
                    d = math.hypot(dx, dy)
                    if d < self.ball_r + 3 and d > 0:
                        nx, ny = dx / d, dy / d
                        v = self.bvx * nx + self.bvy * ny
                        if v < 0:
                            self.bvx -= 1.7 * v * nx; self.bvy -= 1.7 * v * ny
                bb = hx + (RIM + 14) * (1 if s == 0 else -1)  # backboard
                if abs(self.bx - bb) < self.ball_r and hy - 90 < self.by < hy + 10:
                    self.bvx = -self.bvx * 0.7
                    self.bx = bb - self.ball_r * (1 if s == 0 else -1)
                if py < hy <= self.by and abs(self.bx - hx) < RIM - self.ball_r * 0.4 and self.bvy > 0:
                    scored = s
            if self.cool <= 0:
                for i, pl in enumerate(self.p):
                    if math.dist(pl.hand(), (self.bx, self.by)) < self.ball_r + 12:
                        self.holder = i
                        self.touches[i] += 1
                        break
        self.t += 1
        if scored is not None:
            self.scores[scored] += 1
            self._serve(1 - scored)
        done = max(self.scores) >= self.first_to or self.t >= self.max_frames
        return (self.obs(0), self.obs(1)), done, scored

    def snapshot(self):
        return {"t": self.t, "scores": list(self.scores), "ball": (self.bx, self.by, self.ball_r),
                "holder": self.holder,
                "players": [{"x": q.x, "y": q.y, "tilt": q.tilt, "h": q.h, "hand": q.hand(), "sh": q.shoulder(),
                             "press": q.press} for q in self.p]}


def bot_policy(game, i):
    """Scripted opponent: chase the ball, jump to grab it, release near the top of the swing."""
    me = game.p[i]
    hand = me.hand()
    if game.holder == i:
        hx, _ = HOOP[i]
        near = abs(hx - me.x) < 330
        return not (near and me.arm > 2.0 and me.vy > -3)
    ball_dx = (game.bx - me.x) * me.dir
    if game.holder is None and ball_dx > -40 and math.dist(hand, (game.bx, game.by)) < 220:
        return True
    return ball_dx > 60 and me.y >= FLOOR - 0.5 and game.t % 24 < 2
