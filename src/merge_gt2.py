# Merge dense GT segments (_work/gt2/V*_s*.json) into one GT per video with per-frame boxes.
# Dedupe across overlapping segments by box IoU on common keyframes; flag class/zone conflicts.
import json, glob, collections, numpy as np, sys, os
R = 'D:/06_Project/03_Pribadi/202611_CVSIG/_work/'
NF = {'V1': 1551, 'V2': 1558}

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    I = ix * iy; U = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - I
    return I / U if U > 0 else 0

def keyframes(g, cand):
    kf = {}
    for s in g.get('segments', []):
        for b in cand.get(s['cid'], []):
            if s['f_from'] <= b[0] <= s['f_to']: kf[b[0]] = list(b[1:5])
    for k in g.get('manual_kf', []): kf[int(k[0])] = list(map(float, k[1:5]))
    return kf

def dense(kf, f0, f1):
    fs = sorted(kf)
    if not fs: return {}
    out = {}
    for f in range(max(f0, fs[0]), min(f1, fs[-1]) + 1):
        j = np.searchsorted(fs, f)
        if j < len(fs) and fs[j] == f: out[f] = kf[f]; continue
        a, b = fs[j - 1], fs[j]; t = (f - a) / (b - a)
        out[f] = [kf[a][i] * (1 - t) + kf[b][i] * t for i in range(4)]
    return out

for V in ['V1', 'V2']:
    cand = {c['cid']: c['boxes'] for c in json.load(open(R + f'cand_{V}.json'))}
    items = []
    for f in sorted(glob.glob(R + f'gt2/{V}_s*.json')):
        d = json.load(open(f)); d = d['vehicles'] if isinstance(d, dict) else d
        for g in d:
            kf = keyframes(g, cand)
            g['_dense'] = dense(kf, g['first_frame'], g['last_frame'])
            g['_occ'] = [tuple(o) for o in g.get('occluded', [])]
            items.append(g)
    # union-find on overlap IoU
    par = list(range(len(items)))
    def find(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i], items[j]
            if a['key'].split('-')[1] == b['key'].split('-')[1]: continue  # same segment
            com = sorted(set(a['_dense']) & set(b['_dense']))[::5]
            if len(com) < 2: continue
            m = np.mean([iou(a['_dense'][f], b['_dense'][f]) for f in com])
            if m > 0.3: par[find(j)] = find(i)
    groups = collections.defaultdict(list)
    for i in range(len(items)): groups[find(i)].append(items[i])
    out = []
    for gs in groups.values():
        gs.sort(key=lambda g: g['first_frame'])
        d = {}
        for g in gs: d.update(g['_dense'])
        clss = [g['cls'] for g in gs]; orig = [g['origin_zone'] for g in gs]; ex = [g['exit_zone'] for g in gs]
        conf = []
        if len(set(clss)) > 1: conf.append('cls ' + '/'.join(clss))
        if len(set(orig)) > 1: conf.append('origin ' + '/'.join(orig))
        if len(set(ex)) > 1: conf.append('exit ' + '/'.join(ex))
        out.append(dict(keys=[g['key'] for g in gs], cls=gs[-1]['cls'] if len(set(clss)) > 1 else clss[0],
                        first_frame=min(g['first_frame'] for g in gs), last_frame=max(g['last_frame'] for g in gs),
                        origin_zone=gs[0]['origin_zone'], exit_zone=gs[-1]['exit_zone'],
                        confidence='low' if any(g['confidence'] != 'high' for g in gs) else 'high',
                        conflicts=conf, occluded=[o for g in gs for o in g['_occ']],
                        notes=' || '.join(f"{g['key']}: {g.get('notes', '')}" for g in gs),
                        boxes={str(k): [round(v, 1) for v in d[k]] for k in sorted(d)}))
    out.sort(key=lambda g: g['first_frame'])
    for n, g in enumerate(out, 1): g['gid'] = f'{V}-{n:02d}'
    json.dump(out, open(R + f'gt2/merged_{V}.json', 'w'))
    print('=====', V, len(out))
    for g in out:
        print(g['gid'], g['keys'], g['cls'], g['first_frame'], g['last_frame'], g['origin_zone'], '->', g['exit_zone'], g['confidence'], g['conflicts'])
