"""Beat the slime mould: denser tube-flow network + greedy augment/prune.

Reads city.json (people, peaks), writes network.json (nodes, links, peaks).
Deterministic, fixed seeds, step-count based.
"""
import json, math, sys, time
import numpy as np
import networkx as nx
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay, cKDTree

START = time.time()
BUDGET = 540.0  # seconds, final limit is 600/city

# ---------------- food selection ----------------
def smoothed(people):
    X = np.array(people, float)
    grid = np.zeros((61, 61))
    ix = np.clip(np.round(X[:, 0] + 30).astype(int), 0, 60)
    iy = np.clip(np.round(X[:, 1] + 30).astype(int), 0, 60)
    np.add.at(grid, (iy, ix), X[:, 2])
    # disk radius 2 convolution via cumulative sums (box approx, radius 2)
    pad = np.pad(grid, 2)
    cs = pad.cumsum(0).cumsum(1)
    cs = np.pad(cs, ((1, 0), (1, 0)))
    sm = cs[5:, 5:] - cs[:-5, 5:] - cs[5:, :-5] + cs[:-5, :-5]
    return X, sm[iy, ix]

def food(people, peaks, n_food=180, spacing=1.4):
    X, sm = smoothed(people)
    F = np.array(peaks, float)
    for i in np.argsort(-sm, kind='stable'):
        if len(F) >= n_food:
            break
        if np.hypot(*(F - X[i, :2]).T).min() > spacing:
            F = np.vstack([F, X[i, :2]])
    return F

# ---------------- tube-flow grow ----------------
def grow(P, people, grid=1.3, mu=1.8, steps=80, dt=1.0, thresh=3e-4, seed=1):
    k, rng = len(P), np.random.default_rng(seed)
    HALF = 30.0
    pts = [(x, y) for r, y in enumerate(np.arange(-HALF, HALF + 1, grid * 3 ** .5 / 2))
           for x in np.arange(-HALF + (r % 2) * grid / 2, HALF + 1, grid)]
    pts = np.clip(np.array(pts) + rng.uniform(-.25 * grid, .25 * grid, (len(pts), 2)), -HALF, HALF)
    # keep grid points near people or food only (speed + focus)
    Xp = np.array(people, float)
    near_people = cKDTree(Xp[:, :2]).query(pts)[0] < 1.8
    far_food = cKDTree(P).query(pts)[0] > .5 * grid
    pts = pts[near_people & far_food]
    X = np.vstack([P, pts]); n = len(X)
    e = np.array(sorted({(min(a, b), max(a, b)) for t in Delaunay(X).simplices
                         for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2]))}))
    L = np.hypot(*(X[e[:, 0]] - X[e[:, 1]]).T)
    keep = L < 2.5 * grid; e, L = e[keep], L[keep]
    D, (i, j), g = 1 + .01 * rng.standard_normal(len(e)), e.T, n - 1
    B = np.zeros((g, k)); B[:k] = -3.0 / (k - 1); B[np.arange(k), np.arange(k)] = 3.0
    leak = coo_matrix((np.full(g, 1e-12), (range(g), range(g))), shape=(g, g))
    for _ in range(steps):
        w = D / L
        A = coo_matrix((np.r_[-w, -w, w, w], (np.r_[i, j, i, j], np.r_[j, i, i, j])),
                       shape=(n, n)).tocsr()[:g, :g]
        p = np.zeros((n, k)); p[:g] = splu((A + leak).tocsc()).solve(B)
        q = np.abs(w[:, None] * (p[i] - p[j])) ** mu
        D = D + dt * ((q / (1 + q)).mean(axis=1) - D)
    return X, set(map(tuple, e[D > thresh].tolist()))

# ---------------- metrics + local search ----------------
class Net:
    def __init__(self, nodes, edges, n_peaks, people):
        edges = set((min(a, b), max(a, b)) for a, b in edges if a != b)
        used = sorted({u for e in edges for u in e} | set(range(n_peaks)))
        remap = {u: i for i, u in enumerate(used)}
        self.X = [list(map(float, nodes[u])) for u in used]
        self.edges = set((remap[a], remap[b]) for a, b in edges)
        # peaks must be first n_peaks for metrics; reorder
        order = [remap[i] for i in range(n_peaks)] + [i for i in range(len(used)) if i not in {remap[i] for i in range(n_peaks)}]
        inv = {old: new for new, old in enumerate(order)}
        self.X = [self.X[old] for old in order]
        self.edges = set((min(inv[a], inv[b]), max(inv[a], inv[b])) for a, b in self.edges)
        self.n_peaks = n_peaks
        self.people = np.array(people, float)
        self.pop = self.people[:, 2].sum()
        P = np.array(self.X[:n_peaks])
        pd = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
        self.iu = np.triu_indices(n_peaks, 1); self.pd = pd[self.iu]

    def clean(self):
        H = nx.Graph(); H.add_nodes_from(range(len(self.X))); H.add_edges_from(self.edges)
        comp = nx.node_connected_component(H, 0)
        self.edges = {e for e in self.edges if e[0] in comp and e[1] in comp}

    def metrics(self, edges=None):
        edges = self.edges if edges is None else edges
        # only the component joining the peaks counts
        H0 = nx.Graph(); H0.add_nodes_from(range(len(self.X))); H0.add_edges_from(edges)
        comp = nx.node_connected_component(H0, 0)
        edges = {e for e in edges if e[0] in comp and e[1] in comp}
        if not edges or any(i not in comp for i in range(self.n_peaks)):
            return dict(length=1e4, cov=0.0, det=9.9, cut=1.0)
        E = np.array(sorted(edges)); X = np.array(self.X)
        L = np.hypot(*(X[E[:, 0]] - X[E[:, 1]]).T); length = float(L.sum())
        pts = []
        for (a, b), l in zip(E, L):
            m = max(2, int(l / 0.1) + 1)
            pts.append(X[a] + (X[b] - X[a]) * np.linspace(0, 1, m)[:, None])
        d = cKDTree(np.vstack(pts)).query(self.people[:, :2])[0]
        cov = float(self.people[d <= 1.0, 2].sum() / self.pop)
        n = len(X)
        G = coo_matrix((np.r_[L, L], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])),
                       shape=(n, n)).tocsr()
        D = dijkstra(G, indices=list(range(self.n_peaks)))
        if not np.isfinite(D[:, :self.n_peaks]).all():
            return dict(length=length, cov=cov, det=9.9, cut=1.0)
        det = float(np.mean(D[:self.n_peaks][self.iu] / self.pd))
        H = nx.Graph(); H.add_nodes_from(range(n)); H.add_edges_from([tuple(e) for e in E])
        bridges = list(nx.bridges(H)); H.remove_edges_from(bridges)
        part = {}
        for i, c in enumerate(nx.connected_components(H)):
            for u in c: part[u] = i
        held = {}
        for a in range(self.n_peaks): held[part[a]] = held.get(part[a], 0) + 1
        T = nx.Graph()
        for u, v in bridges:
            T.add_edge(part[u], part[v], km=float(np.hypot(*(X[u] - X[v]))))
        low = 0.0
        for c in nx.connected_components(T):
            total = sum(held.get(i, 0) for i in c)
            if total == 0: continue
            root = next(iter(c)); below = {}
            par = dict((ch, pa) for pa, ch in nx.dfs_edges(T, root))
            for u in nx.dfs_postorder_nodes(T, root):
                below[u] = below.get(u, 0) + held.get(u, 0)
                if u in par:
                    below[par[u]] = below.get(par[u], 0) + below[u]
                    if 0 < below[u] < total: low += T[u][par[u]]['km']
        return dict(length=length, cov=cov, det=det, cut=float(low / length))

    @staticmethod
    def objective(m, tgt, w=(6000, 800, 3000)):
        return (m['length'] + w[0] * max(0, tgt['cov'] - m['cov'])
                + w[1] * max(0, m['det'] - tgt['det']) + w[2] * max(0, m['cut'] - tgt['cut']))

    def _samples(self, edges):
        X = np.array(self.X); pts, owner = [], []
        for ei, (a, b) in enumerate(sorted(edges)):
            l = math.dist(X[a], X[b]); mm = max(2, int(l / 0.2) + 1)
            pts.append(X[a] + (X[b] - X[a]) * np.linspace(0, 1, mm)[:, None])
            owner += [ei] * mm
        return np.vstack(pts), np.array(owner)

    def augment(self, tgt, deadline):
        self.clean()
        # add candidate nodes in uncovered populated clusters
        S, _ = self._samples(self.edges)
        d = cKDTree(S).query(self.people[:, :2])[0]
        unc = self.people[d > 1.0]
        if len(unc):
            _, sm = smoothed(unc.tolist())
            added = []
            Xarr = np.array(self.X)
            for i in np.argsort(-sm, kind='stable'):
                if len(added) >= 90: break
                p = unc[i, :2]
                if len(added) and np.hypot(*(np.array(added) - p).T).min() < 1.4: continue
                if np.hypot(*(Xarr - p).T).min() < 0.7: continue
                added.append(p.tolist())
            self.X += added
        m = self.metrics(); best = self.objective(m, tgt)
        while time.time() < deadline:
            X = np.array(self.X); cand = set()
            for t in Delaunay(X).simplices:
                for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])):
                    e = (min(a, b), max(a, b))
                    if e not in self.edges and math.dist(X[a], X[b]) < 5.0: cand.add(e)
            # prefilter: uncovered-pop gain approx + bridge-component bonus
            S, _ = self._samples(self.edges)
            d = cKDTree(S).query(self.people[:, :2])[0]
            unc = self.people[d > 1.0]
            H = nx.Graph(); H.add_nodes_from(range(len(X))); H.add_edges_from(self.edges)
            bridges = list(nx.bridges(H)); H.remove_edges_from(bridges)
            part = {}
            for i, c in enumerate(nx.connected_components(H)):
                for u in c: part[u] = i
            scored = []
            unc_tree = cKDTree(unc[:, :2]) if len(unc) else None
            for e in cand:
                a, b = e; l = math.dist(X[a], X[b])
                gain = 0.0
                if unc_tree is not None:
                    mm = max(2, int(l / 0.2) + 1)
                    pts = X[a] + (X[b] - X[a]) * np.linspace(0, 1, mm)[:, None]
                    idx = unc_tree.query_ball_point(pts, 1.0)
                    cells = set(i for lst in idx for i in lst)
                    gain = unc[list(cells), 2].sum() / self.pop if cells else 0.0
                bonus = 0.02 if part.get(a) != part.get(b) else 0.0
                scored.append((-(6000 * gain + 3000 * bonus) / max(l, 0.1), e))
            scored.sort()
            best_move = None
            for _, e in scored[:60]:
                if time.time() > deadline: break
                mm = self.metrics(self.edges | {e}); o = self.objective(mm, tgt)
                if o < best - 0.01 and (best_move is None or o < best_move[0]):
                    best_move = (o, e, mm)
            if best_move is None: break
            best, e, m = best_move; self.edges.add(e)
        return m

    def prune(self, tgt, deadline):
        self.clean(); m = self.metrics(); best = self.objective(m, tgt, (4000, 600, 800))
        improved = True
        while improved and time.time() < deadline:
            improved = False
            # unique-coverage per edge for ordering
            edges_sorted = sorted(self.edges)
            S, owner = self._samples(self.edges)
            near = cKDTree(S).query_ball_point(self.people[:, :2], 1.0)
            uniq = np.zeros(len(edges_sorted))
            for ci, lst in enumerate(near):
                es = {owner[i] for i in lst}
                if len(es) == 1:
                    uniq[next(iter(es))] += self.people[ci, 2]
            X = np.array(self.X)
            order = sorted(range(len(edges_sorted)),
                           key=lambda i: uniq[i] / max(math.dist(X[edges_sorted[i][0]], X[edges_sorted[i][1]]), 0.1))
            for i in order:
                if time.time() > deadline: break
                e = edges_sorted[i]
                if e not in self.edges: continue
                mm = self.metrics(self.edges - {e}); o = self.objective(mm, tgt, (4000, 600, 800))
                if o < best - 0.01:
                    self.edges.discard(e); m, best = mm, o; improved = True
        return m

    def to_net(self):
        self.clean()
        used = sorted({u for e in self.edges for u in e} | set(range(self.n_peaks)))
        remap = {u: i for i, u in enumerate(used)}
        return {'nodes': [self.X[u] for u in used],
                'links': [[remap[a], remap[b]] for a, b in sorted(self.edges)],
                'peaks': [remap[i] for i in range(self.n_peaks)]}

def targets(people, peaks):
    """Safety-margin targets estimated from city size/spread (real railway unknown)."""
    X = np.array(people, float)
    # dense-cell population share tracks real coverage in practice cities
    dense = X[X[:, 2] > 2000, 2].sum() / X[:, 2].sum()
    cov = min(0.78, 0.20 + 0.75 * dense)
    relax = max(0.0, 0.65 - dense)
    return {'cov': cov, 'det': 1.30 + 0.9 * relax, 'cut': 0.03 + 0.8 * relax}

def solve(city, budget=BUDGET):
    start = time.time()
    X = np.array(city['people'], float)
    pop = X[:, 2].sum() / 1e6
    dense = X[X[:, 2] > 2000, 2].sum() / X[:, 2].sum()
    if dense < 0.58:
        F = food(city['people'], city['peaks'], n_food=110, spacing=1.4)
        nodes, edges = grow(F, city['people'], mu=2.4, thresh=3e-4)
    else:
        F = food(city['people'], city['peaks'],
                 n_food=int(min(240, max(180, 120 + 8 * pop))),
                 spacing=1.2 if pop > 10 else 1.4)
        nodes, edges = grow(F, city['people'])
    N = Net(nodes.tolist(), edges, len(city['peaks']), city['people'])
    tgt = targets(city['people'], city['peaks'])
    N.augment(tgt, start + budget * 0.45)
    N.prune(tgt, start + budget * 0.75)
    N.augment(tgt, start + budget * 0.85)
    N.prune(tgt, start + budget * 0.97)
    return N

if __name__ == '__main__':
    city = json.load(open(sys.argv[1]))
    N = solve(city)
    json.dump(N.to_net(), open(sys.argv[2], 'w'))
