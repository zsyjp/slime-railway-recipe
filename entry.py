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
BUDGET = float(__import__("os").environ.get("SLIME_BUDGET","540"))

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



class FastNet:
    def __init__(self, nodes, edges, n_peaks, people, peak_w=None):
        self.X=[list(map(float,p)) for p in nodes]
        self.edges=set((min(a,b),max(a,b)) for a,b in edges if a!=b)
        self.n_peaks=n_peaks
        self.people=np.array(people,float); self.pop=self.people[:,2].sum()
        self.tree=cKDTree(self.people[:,:2])
        self.cache={}
        P=np.array(self.X[:n_peaks])
        pd=np.hypot(P[:,None,0]-P[None,:,0],P[:,None,1]-P[None,:,1])
        self.iu=np.triu_indices(n_peaks,1); self.pd=pd[self.iu]
        w=np.ones(n_peaks) if peak_w is None else np.array(peak_w,float)
        self.peak_w=w
        self.pw=(w[:,None]*w[None,:])[self.iu]; self.pw/=self.pw.sum()
        self._rebuild()
    def elen(self,e):
        a,b=e; return math.dist(self.X[a],self.X[b])
    def cells(self,e):
        c=self.cache.get(e)
        if c is not None: return c
        a,b=e; A=np.array(self.X[a]); B=np.array(self.X[b]); l=math.dist(A,B)
        m=max(2,int(l/0.25)+1); pts=A+(B-A)*np.linspace(0,1,m)[:,None]
        idx=set()
        for lst in self.tree.query_ball_point(pts,1.15): idx.update(lst)
        if idx:
            idx=np.array(sorted(idx)); Q=self.people[idx,:2]
            AB=B-A; t=np.clip(((Q-A)@AB)/max(l*l,1e-9),0,1)
            d=np.hypot(*(Q-(A+t[:,None]*AB)).T)
            c=idx[d<=0.99]
        else: c=np.empty(0,dtype=int)
        self.cache[e]=c; return c
    def _rebuild(self):
        self.count=np.zeros(len(self.people),dtype=np.int32)
        for e in self.edges:
            c=self.cells(e)
            if len(c): self.count[c]+=1
        self.cov_pop=float(self.people[self.count>0,2].sum())
        self.length=float(sum(self.elen(e) for e in self.edges))
    def _det_cut(self,edges):
        n=len(self.X)
        if not edges: return 9.9,1.0
        E=np.array(sorted(edges)); X=np.array(self.X)
        L=np.hypot(*(X[E[:,0]]-X[E[:,1]]).T)
        G=coo_matrix((np.r_[L,L],(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(n,n)).tocsr()
        D=dijkstra(G,indices=list(range(self.n_peaks)))
        if not np.isfinite(D[:,:self.n_peaks]).all(): return 9.9,1.0
        det=float(np.sum(self.pw*D[:self.n_peaks][self.iu]/self.pd))
        adj=[[] for _ in range(n)]
        for ei,(a,b) in enumerate(E): adj[a].append((b,ei)); adj[b].append((a,ei))
        disc=np.full(n,-1); low=np.zeros(n,dtype=int); parent_e=np.full(n,-1); timer=0; bridges=set()
        for s in range(n):
            if disc[s]>=0 or not adj[s]: continue
            disc[s]=low[s]=timer; timer+=1
            iters=[iter(adj[s])]; nodes=[s]
            while nodes:
                u=nodes[-1]; advanced=False
                for v,ei in iters[-1]:
                    if ei==parent_e[u]: continue
                    if disc[v]>=0:
                        low[u]=min(low[u],disc[v])
                    else:
                        parent_e[v]=ei; disc[v]=low[v]=timer; timer+=1
                        nodes.append(v); iters.append(iter(adj[v])); advanced=True; break
                if not advanced:
                    nodes.pop(); iters.pop()
                    if nodes:
                        p=nodes[-1]; low[p]=min(low[p],low[u])
                        if low[u]>disc[p]: bridges.add(parent_e[u])
        comp=np.full(n,-1); cid=0
        for s in range(n):
            if comp[s]>=0: continue
            stack=[s]; comp[s]=cid
            while stack:
                u=stack.pop()
                for v,ei in adj[u]:
                    if ei in bridges or comp[v]>=0: continue
                    comp[v]=cid; stack.append(v)
            cid+=1
        held=np.zeros(cid)
        for a in range(self.n_peaks): held[comp[a]]+=self.peak_w[a]
        total=held.sum()
        badj=[[] for _ in range(cid)]
        for ei in bridges:
            a,b=E[ei]; ca,cb=comp[a],comp[b]
            badj[ca].append((cb,L[ei])); badj[cb].append((ca,L[ei]))
        lowkm=0.0; seen=np.zeros(cid,bool)
        for s in range(cid):
            if seen[s] or not badj[s]: continue
            order=[]; stack=[(s,-1)]; seen[s]=True
            while stack:
                u,p=stack.pop(); order.append((u,p))
                for v,_ in badj[u]:
                    if v!=p and not seen[v]: seen[v]=True; stack.append((v,u))
            below=held.copy()
            for u,p in reversed(order):
                if p>=0:
                    below[p]+=below[u]
                    if 0.01<below[u]<total-0.01:
                        km=[k for v,k in badj[u] if v==p][0]; lowkm+=km
        return det, float(lowkm/max(L.sum(),1e-9))
    def metrics(self,edges=None):
        if edges is None:
            length,cov=self.length,self.cov_pop/self.pop
            det,cut=self._det_cut(self.edges)
        else:
            length=float(sum(self.elen(e) for e in edges))
            cnt=np.zeros(len(self.people),dtype=np.int32)
            for e in edges:
                c=self.cells(e)
                if len(c): cnt[c]+=1
            cov=float(self.people[cnt>0,2].sum()/self.pop)
            det,cut=self._det_cut(edges)
        return dict(length=length,cov=cov,det=det,cut=cut)
    @staticmethod
    def objective(m,tgt,w=(6000,450,1400)):
        return (m['length']+w[0]*max(0,tgt['cov']-m['cov'])
                +w[1]*max(0,m['det']-tgt['det'])+w[2]*max(0,m['cut']-tgt['cut']))
    def apply_add(self,e):
        self.edges.add(e); self.length+=self.elen(e)
        c=self.cells(e)
        if len(c):
            new=c[self.count[c]==0]; self.cov_pop+=float(self.people[new,2].sum()); self.count[c]+=1
    def apply_remove(self,e):
        self.edges.discard(e); self.length-=self.elen(e)
        c=self.cells(e)
        if len(c):
            self.count[c]-=1; lost=c[self.count[c]==0]; self.cov_pop-=float(self.people[lost,2].sum())
    def _component_edges(self,edges):
        adj={}
        for a,b in edges: adj.setdefault(a,[]).append(b); adj.setdefault(b,[]).append(a)
        seen={0}; stack=[0]
        while stack:
            u=stack.pop()
            for v in adj.get(u,[]):
                if v not in seen: seen.add(v); stack.append(v)
        return {e for e in edges if e[0] in seen and e[1] in seen}
    def clean(self):
        keep=self._component_edges(self.edges)
        for e in list(self.edges-keep): self.apply_remove(e)
    def reconnect(self):
        for _ in range(200):
            adj={}
            for a,b in self.edges: adj.setdefault(a,[]).append(b); adj.setdefault(b,[]).append(a)
            seen={0}; stack=[0]
            while stack:
                u=stack.pop()
                for v in adj.get(u,[]):
                    if v not in seen: seen.add(v); stack.append(v)
            missing=[i for i in range(self.n_peaks) if i not in seen]
            if not missing: break
            X=np.array(self.X)
            others=[u for u in adj if u not in seen]+missing
            tree=cKDTree(X[sorted(seen)])
            d,idx=tree.query(X[others])
            j=int(np.argmin(d)); u=others[j]; v=sorted(seen)[idx[j]]
            self.apply_add((min(u,v),max(u,v)))
        self.clean()
    def trial_metrics(self,add=(),remove=()):
        edges=self._component_edges((self.edges|set(add))-set(remove))
        remove=tuple(set(self.edges)-edges)
        add=tuple(e for e in add if e in edges)
        length=sum(self.elen(e) for e in edges)
        delta={}
        for e in remove:
            for i in self.cells(e): delta[i]=delta.get(i,0)-1
        for e in add:
            for i in self.cells(e): delta[i]=delta.get(i,0)+1
        cov_pop=self.cov_pop
        for i,d in delta.items():
            before=self.count[i]>0; after=(self.count[i]+d)>0
            if after and not before: cov_pop+=self.people[i,2]
            elif before and not after: cov_pop-=self.people[i,2]
        det,cut=self._det_cut(edges)
        return dict(length=length,cov=cov_pop/self.pop,det=det,cut=cut)
    def prune(self,tgt,deadline,w=(6000,450,1400)):
        m=self.metrics(); best=self.objective(m,tgt,w)
        while time.time()<deadline:
            cand=[]
            for e in list(self.edges):
                c=self.cells(e); uniq=float(self.people[c[self.count[c]==1],2].sum()/self.pop) if len(c) else 0
                approx=-self.elen(e)+w[0]*max(0,tgt['cov']-(m['cov']-uniq))-w[0]*max(0,tgt['cov']-m['cov'])
                cand.append((approx,e))
            cand.sort(key=lambda z:z[0])
            improved=False
            for approx,e in cand:
                if time.time()>deadline: break
                if approx>25: break
                if e not in self.edges: continue
                mm=self.trial_metrics(remove=[e]); o=self.objective(mm,tgt,w)
                if o<best-0.01:
                    self.apply_remove(e); self.clean(); m,best=mm,o; improved=True
            if not improved: break
        return m
    def augment(self,tgt,deadline,w=(6000,450,1400),maxlen=5.0):
        m=self.metrics(); best=self.objective(m,tgt,w)
        while time.time()<deadline:
            used=sorted({u for e in self.edges for u in e}|set(range(self.n_peaks)))
            X=np.array(self.X); cand=set()
            for t in Delaunay(X[used]).simplices:
                for a,b in ((t[0],t[1]),(t[1],t[2]),(t[0],t[2])):
                    u,v=used[a],used[b]; e=(min(u,v),max(u,v))
                    if e not in self.edges and math.dist(X[u],X[v])<maxlen: cand.add(e)
            scored=[]
            for e in cand:
                c=self.cells(e); gain=float(self.people[c[self.count[c]==0],2].sum()/self.pop) if len(c) else 0
                approx=self.elen(e)-w[0]*min(gain,max(0,tgt['cov']-m['cov']))
                scored.append((approx,e))
            scored.sort(key=lambda z:z[0])
            best_move=None
            for approx,e in scored[:80]:
                if time.time()>deadline: break
                mm=self.trial_metrics(add=[e]); o=self.objective(mm,tgt,w)
                if o<best-0.01 and (best_move is None or o<best_move[0]): best_move=(o,e,mm)
            if best_move is None: break
            best,e,m=best_move; self.apply_add(e)
        return m
    def swap(self,tgt,deadline,w=(6000,450,1400)):
        m=self.metrics(); best=self.objective(m,tgt,w)
        while time.time()<deadline:
            used=sorted({u for e in self.edges for u in e}|set(range(self.n_peaks)))
            X=np.array(self.X); cand=set()
            for t in Delaunay(X[used]).simplices:
                for a,b in ((t[0],t[1]),(t[1],t[2]),(t[0],t[2])):
                    u,v=used[a],used[b]; e=(min(u,v),max(u,v))
                    if e not in self.edges and math.dist(X[u],X[v])<4.5: cand.add(e)
            adj={}
            for a,b in self.edges: adj.setdefault(a,[]).append(b); adj.setdefault(b,[]).append(a)
            pairs=[]
            for f in cand:
                c=self.cells(f); gain=float(self.people[c[self.count[c]==0],2].sum()/self.pop) if len(c) else 0
                near=set()
                for u in f:
                    for v in adj.get(u,[]):
                        near.add((min(u,v),max(u,v)))
                        for z in adj.get(v,[]): near.add((min(v,z),max(v,z)))
                for e in near:
                    if e==f: continue
                    ce=self.cells(e); uniq=float(self.people[ce[self.count[ce]==1],2].sum()/self.pop) if len(ce) else 0
                    pairs.append((self.elen(f)-self.elen(e)+w[0]*(uniq-gain)*0.5,f,e))
            pairs.sort(key=lambda z:z[0])
            best_move=None; seen=set()
            for approx,f,e in pairs[:400]:
                if time.time()>deadline: break
                if (f,e) in seen: continue
                seen.add((f,e))
                mm=self.trial_metrics(add=[f],remove=[e]); o=self.objective(mm,tgt,w)
                if o<best-0.01 and (best_move is None or o<best_move[0]): best_move=(o,f,e,mm)
            if best_move is None: break
            best,f,e,m=best_move; self.apply_remove(e); self.apply_add(f); self.clean()
        return self.metrics()
    def _move_node(self,u,trial,nbs):
        incident=[(min(u,v),max(u,v)) for v in nbs]
        for e in incident: self.apply_remove(e)
        self.X[u]=list(map(float,trial))
        for e in incident: self.cache.pop(e,None)
        for e in incident: self.apply_add(e)
        return incident
    def relocate(self,tgt,deadline,w=(6000,450,1400),wide=False):
        best=self.objective(self.metrics(),tgt,w); improved=True; passes=0
        while improved and time.time()<deadline and passes<6:
            improved=False; passes+=1
            adj={}
            for a,b in self.edges: adj.setdefault(a,[]).append(b); adj.setdefault(b,[]).append(a)
            nodes=[u for u in adj if u>=self.n_peaks and len(adj[u])>=2]
            nodes.sort(key=lambda u:-sum(math.dist(self.X[u],self.X[v]) for v in adj[u]))
            for u in nodes:
                if time.time()>deadline: break
                adj2={}
                for a,b in self.edges: adj2.setdefault(a,[]).append(b); adj2.setdefault(b,[]).append(a)
                if u not in adj2 or len(adj2[u])<2: continue
                nbs=adj2[u]; orig=np.array(self.X[u],float)
                cent=np.mean([self.X[v] for v in nbs],axis=0)
                trials=[cent,(orig+cent)/2]
                if wide:
                    for dx,dy in [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]:
                        for s in (0.3,0.6):
                            trials.append(orig+np.array([dx,dy],float)*s/math.hypot(dx,dy))
                d=np.hypot(self.people[:,0]-orig[0],self.people[:,1]-orig[1])
                idx=np.where(d<2.5)[0]; unc=idx[self.count[idx]==0]
                if len(unc) and self.people[unc,2].sum()>0:
                    pc=np.average(self.people[unc,:2],axis=0,weights=self.people[unc,2])
                    trials+=[pc,(orig+pc)/2]
                best_trial=None
                for trial in trials:
                    trial=np.clip(trial,-30,30)
                    if math.dist(orig,trial)<0.05: continue
                    incident=[(min(u,v),max(u,v)) for v in nbs]
                    saved={e:self.cache.get(e) for e in incident}
                    self._move_node(u,trial,nbs)
                    o=self.objective(self.metrics(),tgt,w)
                    if o<best-0.01 and (best_trial is None or o<best_trial[0]):
                        best_trial=(o,list(map(float,trial)))
                    for e in incident: self.apply_remove(e)
                    self.X[u]=list(map(float,orig))
                    for e in incident:
                        self.cache.pop(e,None)
                        if saved[e] is not None: self.cache[e]=saved[e]
                    for e in incident: self.apply_add(e)
                if best_trial is not None:
                    self._move_node(u,best_trial[1],nbs)
                    best=best_trial[0]; improved=True
        return self.metrics()
    def relocate2(self,tgt,deadline,w=(6000,450,1400)):
        return self.relocate(tgt,deadline,w,wide=True)
    def snapshot(self):
        return (list(map(list,self.X)),set(self.edges),self.length,self.cov_pop,self.count.copy(),dict(self.cache))
    def restore(self,s):
        self.X,self.edges,self.length,self.cov_pop,self.count,self.cache=list(map(list,s[0])),set(s[1]),s[2],s[3],s[4].copy(),dict(s[5])
    def steiner(self,tgt,deadline,w=(6000,450,1400)):
        best=self.objective(self.metrics(),tgt,w)
        unc=np.where(self.count==0)[0]; pts=[]
        if len(unc):
            for i in unc[np.argsort(-self.people[unc,2])]:
                p=self.people[i,:2]
                if pts and np.hypot(np.array(pts)[:,0]-p[0],np.array(pts)[:,1]-p[1]).min()<1.6: continue
                pts.append(p.tolist())
                if len(pts)>=40: break
        for p in pts:
            if time.time()>deadline: break
            used=sorted({u for e in self.edges for u in e}|set(range(self.n_peaks)))
            X=np.array(self.X); d=np.hypot(X[used,0]-p[0],X[used,1]-p[1])
            nn=[used[i] for i in np.argsort(d)[:3]]
            if d.min()>3.5: continue
            snap=self.snapshot(); u=len(self.X); self.X.append(list(p))
            for v in nn: self.apply_add((min(u,v),max(u,v)))
            self.prune(tgt,min(deadline,time.time()+6),w)
            o=self.objective(self.metrics(),tgt,w)
            if o<best-0.01: best=o
            else: self.restore(snap)
        return self.metrics()
    def to_net(self):
        used=sorted({u for e in self.edges for u in e}|set(range(self.n_peaks)))
        remap={u:i for i,u in enumerate(used)}
        return {'nodes':[self.X[u] for u in used],
                'links':[[remap[a],remap[b]] for a,b in sorted(self.edges)],
                'peaks':[remap[i] for i in range(self.n_peaks)]}
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist

class Alt2:
    """Peak-MST skeleton + greedy prize chords/branches + prune + swap.
    food_fn(people, peaks, n_food_total, spacing) -> array, peaks first."""
    def __init__(self,city,covT,detT,cutT,food_fn,W=(6000,450,1400),spacing=1.3,n_food=240,knn=10,maxlen=7.5,split=4.0):
        self.people=np.array(city['people'],float); self.pop=self.people[:,2].sum()
        self.peaks=np.array(city['peaks'],float); self.np=len(self.peaks)
        self.X=np.array(food_fn(city['people'],city['peaks'],n_food=len(city['peaks'])+n_food,spacing=spacing),float)
        self.split_edges=None
        if split:
            M0=minimum_spanning_tree(cdist(self.peaks,self.peaks)).tocoo()
            extra=[]; self.split_edges=[]
            for a,b in zip(M0.row,M0.col):
                a,b=int(a),int(b); l=float(np.hypot(*(self.peaks[a]-self.peaks[b])))
                seg=max(1,int(np.ceil(l/split))); prev=a
                for k in range(1,seg):
                    p=self.peaks[a]+(self.peaks[b]-self.peaks[a])*(k/seg)
                    extra.append(p); node=len(self.X)+len(extra)-1
                    self.split_edges.append((min(prev,node),max(prev,node))); prev=node
                self.split_edges.append((min(prev,b),max(prev,b)))
            if extra: self.X=np.vstack([self.X,np.array(extra)])
        self.n=len(self.X)
        self.covT,self.detT,self.cutT,self.W=covT,detT,cutT,W
        cand=set()
        for t in Delaunay(self.X).simplices:
            for a,b in ((t[0],t[1]),(t[1],t[2]),(t[0],t[2])): cand.add((min(a,b),max(a,b)))
        D=cdist(self.X,self.X)
        for a in range(self.n):
            for b in np.argsort(D[a])[1:knn+1]: cand.add((min(a,int(b)),max(a,int(b))))
        for a in range(self.np):
            for b in range(a+1,self.np):
                if D[a,b]<=16: cand.add((a,b))
        M=minimum_spanning_tree(cdist(self.peaks,self.peaks)).tocoo()
        self.edges=set()
        if self.split_edges is not None:
            for e in self.split_edges: cand.add(e); self.edges.add(e)
        else:
            for a,b in zip(M.row,M.col):
                e=(min(int(a),int(b)),max(int(a),int(b))); cand.add(e); self.edges.add(e)
        cand={e for e in cand if np.hypot(*(self.X[e[0]]-self.X[e[1]]))<=maxlen or e in self.edges or (e[0]<self.np and e[1]<self.np)}
        self.cand=sorted(cand); self.cidx={e:i for i,e in enumerate(self.cand)}
        self.ca=np.array([e[0] for e in self.cand]); self.cb=np.array([e[1] for e in self.cand])
        self.elen=np.hypot(*(self.X[self.ca]-self.X[self.cb]).T)
        tree=cKDTree(self.people[:,:2])
        self.bits=np.zeros((len(self.cand),len(self.people)),dtype=bool)
        for i,(a,b) in enumerate(self.cand):
            m=max(2,int(self.elen[i]/0.2)+1)
            pts=self.X[a]+(self.X[b]-self.X[a])*np.linspace(0,1,m)[:,None]
            for lst in tree.query_ball_point(pts,1.0):
                if lst: self.bits[i,lst]=True
        P=self.peaks; pd=np.hypot(P[:,None,0]-P[None,:,0],P[:,None,1]-P[None,:,1])
        self.iu=np.triu_indices(self.np,1); self.pd=pd[self.iu]
        self.evals=0
    def metrics(self,edges):
        self.evals+=1
        E=sorted(edges)
        adj=[[] for _ in range(self.n)]
        for ei,(a,b) in enumerate(E):
            adj[a].append((b,ei)); adj[b].append((a,ei))
        comp=set([0]); stack=[0]
        while stack:
            u=stack.pop()
            for v,_ in adj[u]:
                if v not in comp: comp.add(v); stack.append(v)
        if any(i not in comp for i in range(self.np)):
            return dict(length=1e4,cov=0.0,det=9.9,cut=1.0,covered=np.zeros(len(self.people),bool),
                        Dall=None,part=np.zeros(self.n,dtype=int),comp=comp,bridges=[],E=E)
        E=[e for e in E if e[0] in comp and e[1] in comp]
        idx=np.array([self.cidx[e] for e in E]); L=self.elen[idx]; length=float(L.sum())
        covered=self.bits[idx].any(axis=0)
        cov=float(self.people[covered,2].sum()/self.pop)
        Ea=np.array(E)
        G=coo_matrix((np.r_[L,L],(np.r_[Ea[:,0],Ea[:,1]],np.r_[Ea[:,1],Ea[:,0]])),shape=(self.n,self.n)).tocsr()
        Dall=dijkstra(G,indices=list(range(self.np)))
        det=float(np.mean(Dall[:,:self.np][self.iu]/self.pd))
        adj=[[] for _ in range(self.n)]
        for ei,(a,b) in enumerate(E):
            adj[a].append((b,ei)); adj[b].append((a,ei))
        disc=np.full(self.n,-1); low=np.zeros(self.n,dtype=int); timer=0; bridge_ei=set()
        sys.setrecursionlimit(10000)
        def dfs(u,pe):
            nonlocal timer
            disc[u]=low[u]=timer; timer+=1
            for v,ei in adj[u]:
                if ei==pe: continue
                if disc[v]>=0:
                    low[u]=min(low[u],disc[v])
                else:
                    dfs(v,ei); low[u]=min(low[u],low[v])
                    if low[v]>disc[u]: bridge_ei.add(ei)
        dfs(0,-1)
        part=np.full(self.n,-1); pc=0
        for s in comp:
            if part[s]>=0: continue
            stack=[s]; part[s]=pc
            while stack:
                u=stack.pop()
                for v,ei in adj[u]:
                    if ei in bridge_ei or part[v]>=0: continue
                    part[v]=pc; stack.append(v)
            pc+=1
        held=np.zeros(pc,dtype=int)
        for a in range(self.np): held[part[a]]+=1
        tadj=[[] for _ in range(pc)]; bridges=[]
        for ei in bridge_ei:
            a,b=E[ei]; bridges.append((a,b))
            tadj[part[a]].append((part[b],float(L[ei]))); tadj[part[b]].append((part[a],float(L[ei])))
        low_km=0.0; seen=np.zeros(pc,dtype=bool)
        for s in range(pc):
            if seen[s]: continue
            order=[]; stack=[s]; seen[s]=True; par={s:-1}; parkm={}
            while stack:
                u=stack.pop(); order.append(u)
                for v,km in tadj[u]:
                    if not seen[v]: seen[v]=True; par[v]=u; parkm[v]=km; stack.append(v)
            total=sum(held[u] for u in order)
            if total==0: continue
            below={u:held[u] for u in order}
            for u in reversed(order):
                if par[u]>=0:
                    if 0<below[u]<total: low_km+=parkm[u]
                    below[par[u]]+=below[u]
        return dict(length=length,cov=cov,det=det,cut=float(low_km/length),covered=covered,
                    Dall=Dall,part=part,comp=comp,bridges=bridges,E=E,idx=idx)
    def obj(self,m):
        Wc,Wd,Wk=self.W
        return m['length']+Wc*max(0,self.covT-m['cov'])+Wd*max(0,m['det']-self.detT)+Wk*max(0,m['cut']-self.cutT)
    def _util(self,m,soft=False):
        if soft:
            Wc,Wd,Wk=(2500,500,1200)
            wc=self.W[0] if m['cov']<self.covT else Wc
            wd=self.W[1] if m['det']>self.detT else Wd
            wk=self.W[2] if m['cut']>self.cutT else Wk
        else:
            Wc,Wd,Wk=self.W
            wc=Wc if m['cov']<self.covT else 0.0
            wd=Wd if m['det']>self.detT else 0.0
            wk=Wk if m['cut']>self.cutT else 0.0
        unc=np.where(m['covered'],0.0,self.people[:,2])
        util=wc*(self.bits@unc)/self.pop-self.elen.copy()
        incomp=np.zeros(self.n,dtype=bool); incomp[list(m['comp'])]=True
        both=incomp[self.ca]&incomp[self.cb]; either=incomp[self.ca]|incomp[self.cb]
        if wk:
            part=m['part']; pc=int(part.max())+1
            if m['bridges']:
                ba=np.array([part[a] for a,b in m['bridges']]); bb=np.array([part[b] for a,b in m['bridges']])
                bk=np.array([np.hypot(*(self.X[a]-self.X[b])) for a,b in m['bridges']])
                TG=coo_matrix((np.r_[bk,bk],(np.r_[ba,bb],np.r_[bb,ba])),shape=(pc,pc)).tocsr()
                TD=dijkstra(TG); TD[~np.isfinite(TD)]=0.0
                cover=TD[part[self.ca],part[self.cb]]
            else: cover=np.zeros(len(self.cand))
            util+=np.where(both,wk*(cover+m['cut']*self.elen)/max(m['length'],1),0.0)
        inedge=np.zeros(len(self.cand),dtype=bool)
        for e in self.edges: inedge[self.cidx[e]]=True
        util[inedge]=-1e18; util[~either]=-1e18
        if wd and m['Dall'] is not None:
            top=np.argsort(-util)[:120]
            Dall=m['Dall']; cur=Dall[:,:self.np]
            for i in top:
                if not both[i]: continue
                a,b=self.cand[i]
                via=np.minimum(Dall[:,a][:,None]+self.elen[i]+Dall[:,b][None,:],
                               Dall[:,b][:,None]+self.elen[i]+Dall[:,a][None,:])
                util[i]+=wd*float((np.maximum(0,cur-via)[self.iu]/self.pd).mean())
        return util
    def greedy_add(self,deadline,label=''):
        m=self.metrics(self.edges)
        while time.time()<deadline:
            if m['cov']>=self.covT and m['det']<=self.detT and m['cut']<=self.cutT: break
            util=self._util(m)
            order=np.argsort(-util)[:25]
            if util[order[0]]<=0: break
            best=self.obj(m); move=None
            for i in order:
                if util[i]<=-2: break
                e=self.cand[i]; mm=self.metrics(self.edges|{e}); o=self.obj(mm)
                if o<best-0.05 and (move is None or o<move[0]): move=(o,e,mm)
            if move is None: break
            _,e,m=move; self.edges.add(e)
        return m
    def prune(self,deadline,label=''):
        m=self.metrics(self.edges); best=self.obj(m); improved=True; passes=0
        while improved and time.time()<deadline and passes<8:
            improved=False; passes+=1
            E=sorted(self.edges); idx=np.array([self.cidx[e] for e in E])
            cnt=self.bits[idx].sum(axis=0)
            uniq=np.array([self.people[self.bits[i]&(cnt==1),2].sum() for i in idx])/self.pop
            order=[E[i] for i in np.argsort(uniq/np.maximum(self.elen[idx],0.1))]
            for e in order:
                if time.time()>=deadline: break
                if e not in self.edges: continue
                mm=self.metrics(self.edges-{e}); o=self.obj(mm)
                if o<best-0.05:
                    self.edges.discard(e); m,best=mm,o; improved=True
        return m
    def swap_pass(self,deadline,topk=30):
        m=self.metrics(self.edges); best=self.obj(m)
        while time.time()<deadline:
            util=self._util(m,soft=True); order=np.argsort(-util)[:topk]
            move=None
            for i in order:
                if time.time()>=deadline: break
                e=self.cand[i]; base=self.edges|{e}
                for r in [None]+sorted(self.edges):
                    es=base if r is None else base-{r}
                    mm=self.metrics(es); o=self.obj(mm)
                    if o<best-0.05 and (move is None or o<move[0]): move=(o,es,mm)
            if move is None: break
            best,self.edges,m=move[0],set(move[1]),move[2]
        return m
W=(6000,450,1400)
def targets(people, peaks):
    X=np.array(people,float); P=np.array(peaks,float)
    pop=X[:,2].sum(); pop_M=max(pop/1e6,0.1)
    dense=X[X[:,2]>2000,2].sum()/pop
    r=np.hypot(X[:,0],X[:,1]); o=np.argsort(r)
    r50=float(r[o][np.searchsorted(np.cumsum(X[o,2])/pop,0.5)])
    pair=float(np.mean(np.hypot(P[:,None,0]-P[None,:,0],P[:,None,1]-P[None,:,1])[np.triu_indices(len(P),1)])) if len(P)>1 else 20.0
    _,sm=smoothed(people)
    sm10=float(X[sm>10000,2].sum()/pop)
    pred_cov=0.5*((0.163+0.918*dense-0.088*math.log(pop_M))+(0.314+0.750*dense-0.0155*r50))
    pred_det=2.767-1.348*sm10
    pred_cut=0.021-1.144*dense+0.0404*pair
    cur_cov=min(0.78,0.20+0.75*dense)
    cov=min(0.80,max(0.42,max(pred_cov+0.030,cur_cov-0.025)))
    det=min(1.50,max(1.35,pred_det-0.055))
    cut=min(0.18,max(0.022,pred_cut*0.5))
    return {'cov':cov,'det':det,'cut':cut}

def solve(city,budget=BUDGET):
    start=time.time(); deadline=start+budget
    X=np.array(city['people'],float); pop=X[:,2].sum()/1e6
    dense=X[X[:,2]>2000,2].sum()/X[:,2].sum()
    tgt=targets(city['people'],city['peaks'])
    W=(6000,900 if tgt['det']<1.40 else 450,2000 if tgt['cut']<0.04 else 1400)
    P=np.array(city['peaks'],float)
    idx=cKDTree(X[:,:2]).query_ball_point(P,2.0)
    lpop=np.array([X[i,2].sum() if i else 0 for i in idx])
    rank=np.argsort(np.argsort(lpop))/max(1,len(P)-1)
    pw=0.75+0.25*rank
    if dense>=0.82 and pop>8:
        F=food(city['people'],city['peaks'],n_food=int(min(240,max(180,120+8*pop))),spacing=1.2 if pop>10 else 1.4)
        nodes,edges=grow(F,city['people'])
        N=FastNet(nodes.tolist(),edges,len(city['peaks']),city['people'],peak_w=pw)
    else:
        alt_budget=budget*0.32
        A=Alt2(city,float(tgt['cov']),float(tgt['det']),float(tgt['cut']),food,W=W,spacing=1.3,split=4.0)
        t0=time.time()
        A.greedy_add(t0+alt_budget*0.45)
        A.prune(t0+alt_budget*0.58)
        A.swap_pass(t0+alt_budget*0.92,topk=30)
        A.prune(t0+alt_budget)
        N=FastNet(A.X.tolist(),A.edges,len(city['peaks']),city['people'],peak_w=pw)
    N.clean(); N.reconnect()
    rem=max(30.0,deadline-time.time()); t0=time.time()
    steps=[(N.prune,.12),(N.relocate,.34),(N.augment,.40),(N.prune,.50),(N.relocate,.68),
           (N.steiner,.78),(N.swap,.86),(N.relocate,.95),(N.prune,1.0)]
    for fn,frac in steps:
        if time.time()>deadline-2: break
        fn(tgt,min(deadline,t0+rem*frac),W)
    rng=np.random.default_rng(11)
    best_obj=N.objective(N.metrics(),tgt,W); best_snap=N.snapshot()
    while time.time()<deadline-15:
        N.relocate2(tgt,min(deadline-5,time.time()+70),W)
        N.swap(tgt,min(deadline-5,time.time()+40),W)
        N.prune(tgt,min(deadline-2,time.time()+20),W)
        o=N.objective(N.metrics(),tgt,W)
        if o<best_obj-0.01:
            best_obj=o; best_snap=N.snapshot(); continue
        if time.time()>deadline-40: break
        N.restore(best_snap)
        edges=sorted(N.edges,key=lambda e:-N.elen(e)+rng.normal(0,0.8))
        for e in edges[:int(rng.integers(3,9))]:
            if e in N.edges: N.apply_remove(e)
        N.reconnect()
        N.augment(tgt,min(deadline-10,time.time()+35),W)
        N.prune(tgt,min(deadline-5,time.time()+25),W)
        N.relocate(tgt,min(deadline-2,time.time()+40),W)
        o=N.objective(N.metrics(),tgt,W)
        if o<best_obj-0.01:
            best_obj=o; best_snap=N.snapshot()
        else:
            N.restore(best_snap)
    N.restore(best_snap)
    N.clean(); N.reconnect()
    return N

if __name__=='__main__':
    city=json.load(open(sys.argv[1]))
    N=solve(city)
    json.dump(N.to_net(),open(sys.argv[2],'w'))
