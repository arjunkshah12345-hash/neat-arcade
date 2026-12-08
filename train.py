"""Evolve players with NEAT (topology + weights). Every generation the champion is replayed
frame by frame and recorded with its network's live activations.
Usage: python train.py --game skygap|dunkduel --gens 120 --pop 150 --workers 4 --out runs/x
"""
import argparse, gzip, json, math, multiprocessing as mp, os, pickle, random, time
import neat
from games import SkyGap, DunkDuel, bot_policy, FPS

HERE = os.path.dirname(os.path.abspath(__file__))
GAME = None
GEN = 0
HOF = []  # past dunk champions (pickled genomes) used as extra opponents


def net_of(genome, config):
    return neat.nn.FeedForwardNetwork.create(genome, config)


def skygap_fitness(genome, config, gen):
    net, tot = net_of(genome, config), 0.0
    for k in range(5):
        g = SkyGap(seed=gen * 7 + k, max_seconds=min(600, 60 + gen * 4))
        o, done = g.obs(), False
        while not done:
            o, done = g.step(net.activate(o)[0] > 0.5)
        tot += g.score + g.t / (FPS * 10)
    return tot / 5


def dunk_match(net, seed, side, opp=None):
    g = DunkDuel(seed=seed, max_seconds=30)
    obs, done = (g.obs(0), g.obs(1)), False
    while not done:
        a = net.activate(obs[side])[0] > 0.5
        b = (opp.activate(obs[1 - side])[0] > 0.5) if opp else bot_policy(g, 1 - side)
        acts = [a, b] if side == 0 else [b, a]
        obs, done, _ = g.step(acts)
    me, them = g.scores[side], g.scores[1 - side]
    return 10 * (me - them) + min(g.touches[side], 12) * 0.5 + min(g.shots[side], 10) * 0.7, me, them


def dunk_fitness(genome, config, gen, hof):
    net, tot = net_of(genome, config), 0.0
    for k in range(2):
        for side in (0, 1):
            tot += dunk_match(net, gen * 11 + k, side)[0]
    for j, h in enumerate(hof[-2:]):  # self-play vs recent champions
        tot += 0.5 * dunk_match(net, gen * 13 + j, j % 2, net_of(h, config))[0]
    return tot


def _eval(args):
    genome, config, gen, hof = args
    return dunk_fitness(genome, config, gen, hof) if GAME == "dunkduel" else skygap_fitness(genome, config, gen)


def graph_of(genome, config):
    cfg = config.genome_config
    ins, outs = list(cfg.input_keys), list(cfg.output_keys)
    conns = [(a, b, round(c.weight, 3)) for (a, b), c in genome.connections.items() if c.enabled]
    hidden = sorted({n for n in genome.nodes if n not in outs} & ({b for _, b, _ in conns} | {a for a, _, _ in conns}))
    # depth = longest path from inputs, for left-to-right layout
    depth = {n: 0 for n in ins}
    for _ in range(len(hidden) + 2):
        for a, b, _ in conns:
            if a in depth and b not in outs:
                depth[b] = max(depth.get(b, 0), depth[a] + 1)
    return {"inputs": ins, "outputs": outs, "hidden": hidden, "conns": conns,
            "depth": {str(k): v for k, v in depth.items()},
            "bias": {str(k): round(genome.nodes[k].bias, 3) for k in genome.nodes}}


def record(genome, config, gen, seconds, matches=1):
    """Replay the champion and keep every frame: game snapshot + node activations."""
    net, frames = net_of(genome, config), []
    keep = [k for k in net.values]
    if GAME == "skygap":
        g = SkyGap(seed=10_000 + gen, max_seconds=seconds)
        o, done = g.obs(), False
        while not done:
            out = net.activate(o)[0]
            o, done = g.step(out > 0.5)
            frames.append({"s": g.snapshot(), "a": [round(net.values[k], 3) for k in keep], "p": out > 0.5})
        summary = {"score": g.score, "seconds": round(g.t / FPS, 1)}
    else:
        summary = {"matches": []}
        for m in range(matches):
            side = m % 2
            g = DunkDuel(seed=10_000 + gen * 5 + m, max_seconds=seconds)
            obs, done = (g.obs(0), g.obs(1)), False
            while not done:
                out = net.activate(obs[side])[0]
                b = bot_policy(g, 1 - side)
                obs, done, _ = g.step([out > 0.5, b] if side == 0 else [b, out > 0.5])
                frames.append({"s": g.snapshot(), "a": [round(net.values[k], 3) for k in keep], "p": out > 0.5, "side": side})
            summary["matches"].append({"side": side, "ai": g.scores[side], "bot": g.scores[1 - side]})
    return {"gen": gen, "keys": keep, "frames": frames, "summary": summary}


def benchmark(genome, config, n):
    """Held-out seeds never used in training."""
    net = net_of(genome, config)
    if GAME == "skygap":
        sc = []
        for s in range(n):
            g = SkyGap(seed=900_000 + s, max_seconds=600)
            o, done = g.obs(), False
            while not done:
                o, done = g.step(net.activate(o)[0] > 0.5)
            sc.append(g.score)
        return {"runs": n, "mean_score": sum(sc) / n, "max": max(sc), "min": min(sc), "scores": sc}
    w = l = d = pf = pa = 0
    for s in range(n):
        _, me, them = dunk_match(net, 900_000 + s, s % 2)
        pf += me; pa += them
        w += me > them; l += me < them; d += me == them
    return {"matches": n, "wins": w, "losses": l, "draws": d, "points_for": pf, "points_against": pa}


def main():
    global GAME
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("--gens", type=int, default=100)
    ap.add_argument("--pop", type=int, default=150)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--minutes", type=float, default=300)
    ap.add_argument("--rec-seconds", type=int, default=60)
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    GAME = a.game
    os.makedirs(f"{a.out}/frames", exist_ok=True)
    n_in = SkyGap.n_inputs if GAME == "skygap" else DunkDuel.n_inputs
    cfg_text = open(f"{HERE}/neat.cfg").read().replace("{N_IN}", str(n_in)).replace("{POP}", str(a.pop))
    open(f"{a.out}/neat.cfg", "w").write(cfg_text)
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                         neat.DefaultStagnation, f"{a.out}/neat.cfg")
    pop = neat.Population(config, seed=1)
    pool = mp.Pool(a.workers, initializer=_init, initargs=(GAME,))
    hist, t0 = [], time.time()

    def evaluate(genomes, config):
        global GEN
        fits = pool.map(_eval, [(g, config, GEN, HOF) for _, g in genomes])
        for (_, g), f in zip(genomes, fits):
            g.fitness = f
        best = max((g for _, g in genomes), key=lambda g: g.fitness)
        rec = record(best, config, GEN, a.rec_seconds, matches=2)
        graph = graph_of(best, config)
        with gzip.open(f"{a.out}/frames/gen{GEN:04d}.json.gz", "wt") as f:
            json.dump({**rec, "graph": graph, "fitness": best.fitness}, f)
        if GAME == "dunkduel":
            HOF.append(pickle.loads(pickle.dumps(best)))
        fs = sorted(g.fitness for _, g in genomes)
        hist.append({"gen": GEN, "best": best.fitness, "median": fs[len(fs) // 2],
                     "nodes": len(graph["hidden"]), "conns": len(graph["conns"]),
                     "species": len(pop.species.species) if pop.species else 0, "rec": rec["summary"],
                     "minutes": round((time.time() - t0) / 60, 1)})
        json.dump(hist, open(f"{a.out}/history.json", "w"))
        pickle.dump(best, open(f"{a.out}/champion.pkl", "wb"))
        print(f"gen {GEN} best {best.fitness:.2f} median {hist[-1]['median']:.2f} hidden {hist[-1]['nodes']} "
              f"conns {hist[-1]['conns']} rec {rec['summary']} {hist[-1]['minutes']}m", flush=True)
        GEN += 1
        if (time.time() - t0) / 60 > a.minutes:
            raise TimeoutError

    try:
        pop.run(evaluate, a.gens)
    except TimeoutError:
        print("time budget reached", flush=True)
    champ = pickle.load(open(f"{a.out}/champion.pkl", "rb"))
    bench = benchmark(champ, config, 100 if GAME == "skygap" else 200)
    json.dump(bench, open(f"{a.out}/benchmark.json", "w"), indent=1)
    final = record(champ, config, 99_999, 300 if GAME == "skygap" else 30, matches=6)
    with gzip.open(f"{a.out}/frames/final.json.gz", "wt") as f:
        json.dump({**final, "graph": graph_of(champ, config), "fitness": champ.fitness}, f)
    print("benchmark", json.dumps({k: v for k, v in bench.items() if k != "scores"}), flush=True)


def _init(game):
    global GAME
    GAME = game


if __name__ == "__main__":
    main()
