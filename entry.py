"""Rail Loom: a cycle-reinforced backbone with demand-driven connecting lines.

Run with two paths, the problem JSON and the new network JSON. The planner has
no inputs other than the population cloud and its required peak coordinates.
"""

import json
import math
import sys

import numpy as np
from scipy.sparse.csgraph import floyd_warshall, minimum_spanning_tree
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def bridges(n, links):
    """DFS intervals identify which candidate links bypass a cut."""
    graph = [[] for _ in range(n)]
    for a, b in links:
        graph[a].append(b)
        graph[b].append(a)
    seen = [0] * n
    low = [0] * n
    timer = 0
    ends = []

    def visit(u, parent):
        nonlocal timer
        timer += 1
        seen[u] = low[u] = timer
        for v in graph[u]:
            if v == parent:
                continue
            if seen[v]:
                low[u] = min(low[u], seen[v])
            else:
                visit(v, u)
                low[u] = min(low[u], low[v])
                if low[v] > seen[u]:
                    ends.append((u, v, seen[v], timer))

    visit(0, -1)
    return np.array(seen), ends


def backbone(p, target, beta, seed):
    n = len(p)
    d = cdist(p, p)
    rng = np.random.default_rng(seed)
    noise = rng.uniform(-0.065, 0.065, (n, n))
    price = d * (1 + 0.5 * (noise + noise.T))
    mst = minimum_spanning_tree(price).tocoo()
    tracks = {tuple(sorted((int(x), int(y)))) for x, y in zip(mst.row, mst.col)}
    # Local chords from the union of the nearest-neighbour lists.
    a, b = np.triu_indices(n, 1)
    length = d[a, b]
    valid = (length <= np.partition(d, min(n - 1, 8), axis=1)[a, min(n - 1, 8)]) | (
        length <= np.partition(d, min(n - 1, 8), axis=1)[b, min(n - 1, 8)]
    )
    a, b, length = a[valid], b[valid], length[valid]
    inv = 1 / (d + np.eye(n))
    np.fill_diagonal(inv, 0)
    G = np.zeros((n, n))
    for x, y in tracks:
        G[x, y] = G[y, x] = d[x, y]
    dist = floyd_warshall(G, directed=False)
    for i in range(n):
        reach = (dist * inv).sum() / (n * (n - 1))
        order, cuts = bridges(n, sorted(tracks))
        exposed = sum(d[u, v] for u, v, _, _ in cuts)
        total = G.sum() * 0.5
        if reach <= target and exposed <= beta * total:
            break
        saved = np.zeros(len(a))
        for u, v, lo, hi in cuts:
            side = (order >= lo) & (order <= hi)
            saved += d[u, v] * (side[a] ^ side[b])
        relief = np.minimum(saved, max(0, exposed - beta * total))
        index = np.where((G[a, b] == 0) & ((saved > 0) | (dist[a, b] > 1.17 * length)))[
            0
        ]
        if not len(index):
            break
        x, y = a[index], b[index]
        # Sum the improvements over all ordered origin/destination pairs.
        alt = dist[x, :, None] + length[index, None, None] + dist[y, None, :]
        gains = np.maximum(0, dist - alt)
        gain = (gains * inv).sum((1, 2)) * 2 / (n * (n - 1))
        objective = (
            np.minimum(gain, max(0.001, reach - target)) + relief[index] * 0.0022
        )
        merit = objective / (price[x, y] + 0.001)
        pos = np.argmax(merit)
        u, v = int(x[pos]), int(y[pos])
        tracks.add((u, v))
        G[u, v] = G[v, u] = d[u, v]
        improved = alt[pos]
        dist = np.minimum(dist, np.minimum(improved, improved.T))
    return sorted(tracks)


def sample(a, b):
    return np.linspace(a, b, max(2, math.ceil(math.dist(a, b) / 0.1) + 1))


def reach(p, edges, xy):
    points = np.concatenate([sample(p[a], p[b]) for a, b in edges])
    return cKDTree(points).query(xy)[0] <= 0.999


def stops(xy, living):
    # Every pair of overlapping access discs supplies two possible shared stops.
    pairs = np.array(sorted(living.query_pairs(1.988)), dtype=int).reshape((-1, 2))
    a, b = pairs.T
    u = xy[b] - xy[a]
    length = np.linalg.norm(u, axis=1)
    offset = np.sqrt(0.995**2 - length**2 / 4) / np.maximum(1e-12, length)
    h = np.column_stack((-u[:, 1], u[:, 0])) * offset[:, None]
    mid = 0.5 * (xy[a] + xy[b])
    combined = np.vstack((mid + h, mid - h))
    ends = np.vstack((pairs, pairs))
    inside = np.max(np.abs(combined), axis=1) < 30.45
    return combined[inside], ends[inside]


def project(q, nodes, links):
    # Use nearby samples only for the initial search. The final point is the
    # exact projection onto the selected line segment.
    coords = np.asarray(nodes)
    i, j = np.asarray(links).T
    segs = [
        np.linspace(
            coords[a],
            coords[b],
            max(2, math.ceil(math.dist(coords[a], coords[b]) / 0.38) + 1),
        )
        for a, b in links
    ]
    samples = np.concatenate(segs)
    source = np.repeat(np.arange(len(links)), [len(v) for v in segs])
    sel = source[cKDTree(samples).query(q)[1]]
    start = coords[i[sel]]
    v = coords[j[sel]] - start
    t = np.clip(((q - start) * v).sum(1) / np.maximum(1e-12, (v * v).sum(1)), 0, 1)
    foot = start + t[:, None] * v
    return sel, t, foot, np.linalg.norm(foot - q, axis=1)


def extend(p, links, xy, population, quota):
    total = population.sum()
    left = population.copy()
    left[reach(p, links, xy)] = 0
    nodes = list(map(tuple, p.tolist()))
    links = list(links)
    living = cKDTree(xy)
    shared, pairs = stops(xy, living)
    top = np.flatnonzero(left > 0)
    top = top[np.argsort(-left[top], kind="stable")[:2300]]
    kinds = np.zeros(len(xy), bool)
    kinds[top] = True
    good = kinds[pairs[:, 0]] & kinds[pairs[:, 1]]
    shared = shared[good]
    pairs = pairs[good]

    def best(scores, n):
        if len(scores) <= n:
            return np.arange(len(scores))
        return np.argpartition(-scores, n)[:n]

    for turn in range(480):
        if left.sum() <= total * (1 - quota):
            break
        active = np.flatnonzero(left > 0)
        if not len(active):
            break
        singles = active[best(left[active], 160)]
        gain = left[pairs[:, 0]] + left[pairs[:, 1]]
        ids = np.flatnonzero((left[pairs[:, 0]] > 0) & (left[pairs[:, 1]] > 0))
        ids = ids[best(gain[ids], 550)]
        aims = np.vstack((xy[singles], shared[ids]))
        chosen, alpha, foot, distance = project(aims, nodes, links)
        dest = aims.copy()
        k = len(singles)
        dest[:k] -= (
            0.994 * (aims[:k] - foot[:k]) / np.maximum(distance[:k, None], 0.998)
        )
        span = np.linalg.norm(dest - foot, axis=1)
        early = best(np.r_[left[singles], gain[ids]] / (0.18 + span), 220)
        cand = np.union1d(early, np.arange(k))
        chosen = chosen[cand]
        alpha = alpha[cand]
        dest = dest[cand]
        foot = foot[cand]
        span = span[cand]
        close = living.query_ball_point((foot + dest) * 0.5, 1 + 0.5 * span)
        rows = np.full((len(cand), max(map(len, close))), len(xy), int)
        for i, cells in enumerate(close):
            rows[i, : len(cells)] = cells
        diff = np.vstack((xy, [[0, 0]]))[rows] - foot[:, None]
        v = dest - foot
        pos = np.clip(
            (diff * v[:, None]).sum(2) / np.maximum(1e-12, (v * v).sum(1))[:, None],
            0,
            1,
        )
        served = ((diff - pos[:, :, None] * v[:, None]) ** 2).sum(2) < 0.998**2
        reward = (served * np.append(left, 0)[rows]).sum(1)
        score = reward / (0.115 + span)
        score[span < 0.0001] = 0
        k = int(np.argmax(score))
        if score[k] <= 0:
            break
        left[rows[k, served[k] & (rows[k] < len(xy))]] = 0
        e = chosen[k]
        a, b = links[e]
        if alpha[k] < 1e-7:
            root = a
        elif alpha[k] > 1 - 1e-7:
            root = b
        else:
            root = len(nodes)
            nodes.append(tuple(foot[k]))
            links[e] = (a, root)
            links.append((root, b))
        links.append((root, len(nodes)))
        nodes.append(tuple(dest[k]))
    return shorter(nodes, links, xy, len(p))


def shorter(nodes, links, xy, peaks):
    """Trim dead ends only to the final unique passenger catchment."""
    p = np.asarray(nodes)
    tree = cKDTree(xy)
    degree = np.bincount(np.ravel(links), minlength=len(nodes))
    count = np.zeros(len(xy), int)
    cells = []
    for i, j in links:
        a, b = p[i], p[j]
        ids = np.asarray(
            tree.query_ball_point(0.5 * (a + b), 1 + math.dist(a, b) * 0.5), int
        )
        v = b - a
        delta = xy[ids] - a
        t = np.clip((delta * v).sum(1) / max(1e-12, v @ v), 0, 1)
        selected = ids[((delta - v * t[:, None]) ** 2).sum(1) <= 0.999**2]
        count[selected] += 1
        cells.append(selected)
    keep = []
    for (i, j), ids in reversed(list(zip(links, cells))):
        if j < peaks or degree[j] != 1 or not len(ids):
            keep.append((i, j))
            continue
        a, b = p[i], p[j]
        length = math.dist(a, b)
        if length < 0.00001:
            keep.append((i, j))
            continue
        v = (b - a) / length
        delta = xy[ids] - a
        projection = delta @ v
        side = (delta**2).sum(1) - projection**2
        needed = projection - np.sqrt(np.maximum(0, 0.999**2 - side))
        new = max(0, float(np.max(needed[count[ids] == 1], initial=0)))
        if new < 0.00001:
            degree[i] -= 1
            count[ids] -= 1
            continue
        new = min(length, new + 0.0001)
        p[j] = p[i] + v * new
        count[ids[needed > new]] -= 1
        keep.append((i, j))
    live = sorted({i for edge in keep for i in edge})
    index = {v: i for i, v in enumerate(live)}
    return p[live].tolist(), [(index[i], index[j]) for i, j in keep]


def tune(p, edges, stretch, limit, seed, xy, pop):
    """Prefer local exchanges over permanent construction of a bypass."""
    rng = np.random.default_rng(seed + 510)
    n = len(p)
    km = cdist(p, p)
    inv = 1 / (km + np.eye(n))
    np.fill_diagonal(inv, 0)
    options = sorted(
        {
            tuple(sorted((a, int(b))))
            for a in range(n)
            for b in np.argsort(km[a], kind="stable")[1:8]
        }
    )
    covered = {}
    if seed:
        tree = cKDTree(xy)
        for i, j in ((a, b) for a in range(n) for b in range(a + 1, n)):
            a, b = p[i], p[j]
            ids = np.asarray(
                tree.query_ball_point(0.5 * (a + b), 1 + math.dist(a, b) * 0.5), int
            )
            v = b - a
            rel = xy[ids] - a
            t = np.clip((rel * v).sum(1) / (v @ v), 0, 1)
            covered[i, j] = ids[((rel - v * t[:, None]) ** 2).sum(1) <= 0.999**2]

    def assess(chosen):
        order, cut = bridges(n, chosen)
        if np.any(order == 0):
            return 1e6, False
        length = sum(km[a, b] for a, b in chosen)
        risk = sum(km[a, b] for a, b, _, _ in cut)
        extra = max(0, risk - limit * length)
        graph = np.zeros((n, n))
        for a, b in chosen:
            graph[a, b] = graph[b, a] = km[a, b]
        ratio = (floyd_warshall(graph, directed=False) * inv).sum() / (n * (n - 1))
        stretch_gap = max(0, ratio - stretch)
        if seed:
            served = np.zeros(len(xy), bool)
            served[np.concatenate([covered[edge] for edge in chosen])] = True
            length -= (265 if seed == 1 else 380) * pop[served].sum() / pop.sum()
        return (
            length + 1.55 * extra + 390 * stretch_gap + 3900 * stretch_gap** 2,
            extra == 0 and stretch_gap == 0,
        )

    state = tuple(sorted(edges))
    value, ok = assess(state)
    best = state
    best_value = value if ok else 1e6
    for it in range(7200 if seed == 2 else 5400):
        attempt = set(state)
        a, b = state[rng.integers(len(state))]
        r = rng.random()
        if r < 0.87:
            attempt.remove((a, b))
        if r > 0.20:
            if r < 0.7:
                root = a if rng.random() < 0.5 else b
                v = int(np.argsort(km[root], kind="stable")[rng.integers(1, min(8, n))])
                attempt.add(tuple(sorted((root, v))))
            else:
                attempt.add(options[rng.integers(len(options))])
        nxt = tuple(sorted(attempt))
        if nxt == state:
            continue
        new, ok = assess(nxt)
        if ok and new < best_value:
            best_value = new
            best = nxt
        temp = 0.08 + 2.28 * (1 - (it % 1800) / 1800) ** 2
        if new <= value or rng.random() < math.exp((value - new) / temp):
            value = new
            state = nxt
        if it % 1800 == 1799 and best_value < 1e6:
            state = best
            value = best_value
    # Exchange a long edge with a shorter local alternative. Repair disconnected
    # cuts only through valid new links, never coincident tracks.
    for sweep in range(3):
        changed = False
        for e in sorted(best, key=lambda q: -km[q]):
            if e not in best:
                continue
            rest = set(best) - {e}
            nxt = tuple(sorted(rest))
            score, good = assess(nxt)
            if good:
                best = nxt
                best_value = score
                changed = True
                continue
            a, b = e
            for name in (a, b):
                choices = np.argsort(km[name], kind="stable")
                for k in choices[1:]:
                    if km[name, k] >= km[a, b] - 0.002:
                        break
                    alt = tuple(sorted((name, int(k))))
                    if alt in rest:
                        continue
                    route = tuple(sorted(rest | {alt}))
                    score, good = assess(route)
                    if good and score < best_value:
                        best = route
                        best_value = score
                        changed = True
                        break
        if not changed:
            break
    return list(best)


def bend(p, edges, xy, pop):
    """Nudge the centres of corridors to serve more nearby people per kilometre."""
    nodes = list(p.tolist())
    tree = cKDTree(xy)
    count = np.zeros(len(xy), int)
    members = []

    def corridor(a, b):
        cen = (a + b) * 0.5
        ids = np.asarray(
            tree.query_ball_point(cen, np.linalg.norm(a - b) * 0.5 + 1), int
        )
        r = xy[ids] - a
        v = b - a
        t = np.clip((r * v).sum(1) / max(1e-12, v @ v), 0, 1)
        return ids[((r - v * t[:, None]) ** 2).sum(1) < 0.998**2]

    for i, j in edges:
        cells = corridor(p[i], p[j])
        count[cells] += 1
        members.append(cells)
    links = []
    for (i, j), covered in zip(edges, members):
        u, v = p[i], p[j]
        count[covered] -= 1
        delta = v - u
        size = np.linalg.norm(delta)
        normal = np.array([-delta[1], delta[0]]) / size

        def served(c):
            return pop[c[count[c] == 0]].sum()

        initial = served(covered)
        best = (initial, None, covered)
        for frac in (0.2, 0.35, 0.5, 0.65, 0.8):
            for offset in (
                -0.64,
                -0.49,
                -0.34,
                -0.25,
                -0.14,
                -0.08,
                -0.038,
                0.038,
                0.08,
                0.14,
                0.25,
                0.34,
                0.49,
                0.64,
            ):
                centre = u + frac * delta + offset * normal
                if np.max(np.abs(centre)) > 30.4:
                    continue
                extra = np.linalg.norm(centre - u) + np.linalg.norm(centre - v) - size
                if extra > 0.037 * size:
                    continue
                fresh = np.union1d(corridor(u, centre), corridor(centre, v))
                value = served(fresh) - extra * pop.sum() * 0.0016
                if value > best[0]:
                    best = (value, centre, fresh)
        count[best[2]] += 1
        if best[1] is None:
            links.append((i, j))
        else:
            h = len(nodes)
            nodes.append(best[1].tolist())
            links.extend([(i, h), (h, j)])
    return np.asarray(nodes), links


def split_junctions(p, edges):
    """Share the start of two outgoing links at acute forks.

    Explore a truncated geometric median. Individual stretches remain bounded,
    and a mandatory terminal always retains at least two exits after a split.
    """
    nodes = list(p)
    adj = [set() for _ in p]
    for i, j in edges:
        adj[i].add(j)
        adj[j].add(i)

    def candidate(a, b, c):
        u, v = nodes[b] - nodes[a], nodes[c] - nodes[a]
        x, y = np.linalg.norm(u), np.linalg.norm(v)
        if u @ v < -0.32 * x * y:
            return None
        # Follow the bisector up to the cost of either arm's detour.
        bis = u / x + v / y
        bis /= np.linalg.norm(bis)
        best = None
        for d in (0.055, 0.105, 0.16, 0.22, 0.31, 0.39, 0.48):
            joint = nodes[a] + bis * (d * min(x, y))
            z = math.dist(joint, nodes[a])
            left = math.dist(joint, nodes[b])
            right = math.dist(joint, nodes[c])
            if max((left + z) / x, (right + z) / y) > 1.048:
                break
            gain = x + y - left - right - z
            if gain > 0.03 and (best is None or gain > best[0]):
                best = (gain, a, b, c, joint)
        return best

    choices = []
    for a, around in enumerate(adj):
        if len(around) < 3:
            continue
        for b in sorted(around):
            for c in sorted(around):
                if b < c:
                    part = candidate(a, b, c)
                    if part is not None:
                        choices.append(part)
    occupied = set()
    for gain, a, b, c, point in sorted(choices, key=lambda x: -x[0]):
        if a in occupied or b not in adj[a] or c not in adj[a]:
            continue
        occupied.add(a)
        idx = len(nodes)
        nodes.append(point)
        adj.append({a, b, c})
        adj[a].difference_update((b, c))
        adj[a].add(idx)
        for k in (b, c):
            adj[k].remove(a)
            adj[k].add(idx)
    return np.asarray(nodes), [
        (a, b) for a, around in enumerate(adj) for b in sorted(around) if a < b
    ]


def settle(nodes, links, xy, fixed):
    """Tighten routes without dropping any cell from the service area.

    Visit median candidates one at a time and count coverage by segment.
    A losing proposal has no effect on the next visit.
    """
    q = np.asarray(nodes, float).copy()
    index = cKDTree(xy)
    count = np.zeros(len(xy), int)
    cache = {}
    adj = [[] for _ in nodes]

    def visible(a, b):
        v = b - a
        ids = np.array(
            index.query_ball_point(0.5 * (a + b), 1 + 0.5 * np.linalg.norm(v)), int
        )
        rel = xy[ids] - a
        t = np.clip((rel * v).sum(1) / max(1e-15, v @ v), 0, 1)
        return ids[((rel - t[:, None] * v) ** 2).sum(1) <= 0.999**2]

    for i, j in links:
        ids = visible(q[i], q[j])
        cache[i, j] = cache[j, i] = ids
        count[ids] += 1
        adj[i].append(j)
        adj[j].append(i)
    for turn in range(3):
        for i in range(len(q) - 1, fixed - 1, -1):
            if not adj[i]:
                continue
            nbr = q[adj[i]]
            current = q[i].copy()

            def distances(a, nbr=nbr):
                return np.linalg.norm(nbr - a, axis=1)

            start = distances(current)
            goal = nbr.mean(0)
            if len(nbr) > 2:
                for _ in range(5):
                    weights = 1 / np.maximum(distances(goal), 0.0001)
                    goal = (weights[:, None] * nbr).sum(0) / weights.sum()
            if np.linalg.norm(goal - current) < 0.0001:
                continue
            if len(nbr) == 1:
                towards = current - goal
                goal += towards * 0.02
            old = np.concatenate([cache[i, j] for j in adj[i]])
            np.add.at(count, old, -1)
            vital = old[count[old] == 0]
            for alpha in (1, 0.65, 0.32, 0.16, 0.08, 0.035):
                try_at = current + (goal - current) * alpha
                lengths = distances(try_at)
                if min(lengths) < 0.0001 or sum(lengths) >= sum(start) - 1e-5:
                    continue
                if len(nbr) > 2 and np.max(lengths - start) > 0.095:
                    continue
                trial = [visible(try_at, n) for n in nbr]
                if len(vital) and not np.isin(vital, np.concatenate(trial)).all():
                    continue
                q[i] = try_at
                for j, ids in zip(adj[i], trial):
                    cache[i, j] = cache[j, i] = ids
                break
            for j in adj[i]:
                count[cache[i, j]] += 1
    return q.tolist(), links


def plan(data):
    p = np.array(data["peaks"], float)
    if len(p) < 3:
        return {
            "nodes": p.tolist(),
            "links": [[0, 1]] if len(p) == 2 else [],
            "peaks": list(range(len(p))),
        }
    x = np.array(data["people"], float)
    xy = x[:, :2]
    pop = x[:, 2]
    millions = pop.sum() / 1e6
    # Use local grid scale. Higher urban concentration warrants broader coverage.
    cell_width = np.median(cKDTree(xy).query(xy, k=2)[0][:, 1])
    cell_height = np.median(np.diff(np.unique(xy[:, 1])))
    area = (
        cell_width * cell_height
        if np.isfinite(cell_height) and cell_height > 0.1
        else cell_width**2
    )
    urban = pop[pop >= 3000 * area].sum() / pop.sum()
    concentration = np.sort(pop)[-500:].sum() / pop.sum()
    quota = np.clip(0.149 + 0.68 * urban + 0.13 * concentration, 0.55, 0.75)
    pressure = np.clip((millions - 2.55) / 1.65, 0, 1)
    budget = 0.012 + 0.239 * (1 - pressure)
    reach_limit = 1.353 + 0.084 * (1 - pressure)
    best = None
    for seed in range(3):
        edges = backbone(p, reach_limit, budget, seed)
        trunk = tune(p, edges, reach_limit, budget, seed, xy, pop)
        junctions, parts = split_junctions(p, trunk)
        crossings, sections = bend(junctions, parts, xy, pop)
        crossings, sections = bend(crossings, sections, xy, pop)
        nodes, links = extend(crossings, sections, xy, pop, quota)
        nodes, links = settle(nodes, links, xy, len(p))
        length = sum(math.dist(nodes[i], nodes[j]) for i, j in links)
        # Do not prefer a short network if a more dispersed population
        # exhausted the feeder budget before the service target was met.
        covered = pop[reach(np.asarray(nodes), links, xy)].sum() / pop.sum()
        objective = length + max(0, quota - covered) * 5000
        if best is None or best[0] > objective:
            best = (objective, nodes, links)
    return {"nodes": best[1], "links": best[2], "peaks": list(range(len(p)))}


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf8") as stream:
        result = plan(json.load(stream))
    with open(sys.argv[2], "w", encoding="utf8") as stream:
        json.dump(result, stream, separators=(",", ":"))
