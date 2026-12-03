# Apply reconciler edit ops (gt2/review_<V>.json) to gt2/merged_<V>.json -> gt2/final_<V>.json (+ CSV)
import json, sys, numpy as np, csv
R = 'D:/06_Project/03_Pribadi/202611_CVSIG/_work/gt2/'
def dense(kf):
    fs = sorted(kf); out = {}
    for f in range(fs[0], fs[-1] + 1):
        j = np.searchsorted(fs, f)
        if fs[j] == f: out[f] = kf[f]; continue
        a, b = fs[j - 1], fs[j]; t = (f - a) / (b - a)
        out[f] = [kf[a][i] * (1 - t) + kf[b][i] * t for i in range(4)]
    return {str(k): [round(v, 1) for v in out[k]] for k in out}
rows = []
for V in ['V1', 'V2']:
    G = {g['gid']: g for g in json.load(open(R + f'merged_{V}.json'))}
    try: ops = json.load(open(R + f'review_{V}.json'))
    except FileNotFoundError: ops = []
    ops = ops['ops'] if isinstance(ops, dict) else ops
    nadd = 0; log = []
    for o in ops:
        t = o['op']
        if t == 'set' and o['gid'] in G: G[o['gid']][o['field']] = o['value']
        elif t == 'kf' and o['gid'] in G:
            g = G[o['gid']]; kf = {int(k): v for k, v in g['boxes'].items()}
            lo, hi = min(int(k[0]) for k in o['kf']), max(int(k[0]) for k in o['kf'])
            kf = {k: v for k, v in kf.items() if not (lo <= k <= hi) or k % 5 == 0}
            for k in o['kf']: kf[int(k[0])] = list(map(float, k[1:5]))
            g['boxes'] = dense(kf)
        elif t == 'occluded' and o['gid'] in G: G[o['gid']]['occluded'] = o['spans']
        elif t == 'delete': G.pop(o['gid'], None)
        elif t == 'merge':
            a = G[o['gids'][0]]
            for gid in o['gids'][1:]:
                b = G.pop(gid); a['boxes'].update(b['boxes']); a['keys'] += b['keys']; a['occluded'] += b['occluded']
                a['first_frame'] = min(a['first_frame'], b['first_frame']); a['last_frame'] = max(a['last_frame'], b['last_frame'])
        elif t == 'add':
            nadd += 1; kf = {int(k[0]): list(map(float, k[1:5])) for k in o['kf']}
            gid = f'{V}-A{nadd:02d}'
            G[gid] = dict(gid=gid, keys=['review-add'], cls=o['cls'], first_frame=min(kf), last_frame=max(kf), origin_zone=o['origin_zone'],
                          exit_zone=o['exit_zone'], confidence=o.get('confidence', 'low'), conflicts=[], occluded=o.get('occluded', []),
                          notes='ADDED by reconciler: ' + o.get('evidence', ''), boxes=dense(kf))
        else: log.append('SKIPPED ' + json.dumps(o)[:120])
        if 'evidence' in o and o.get('gid') in G: G[o['gid']]['notes'] += ' || REVIEW: ' + o['evidence']
    out = sorted(G.values(), key=lambda g: g['first_frame'])
    for n, g in enumerate(out, 1): g['gid'] = f'{V}-{n:02d}'
    for g in out:
        b = {int(k) for k in g['boxes']}; g['first_frame'] = min(b); g['last_frame'] = max(b)
    json.dump(out, open(R + f'final_{V}.json', 'w'))
    print(V, 'ops', len(ops), 'vehicles', len(out), *log, sep='\n  ')
    for g in out:
        l2 = g['origin_zone'] in ('TIMUR', 'SELATAN', 'BARAT', 'UTARA') and g['exit_zone'] not in ('STILL_IN_ZONE', 'UNRESOLVED', g['origin_zone'])
        rows.append([V, g['gid'], g['cls'], g['first_frame'], g['last_frame'], f"{g['first_frame']/30:.1f}-{g['last_frame']/30:.1f}",
                     g['origin_zone'], g['exit_zone'], 'Ya' if l2 else 'Tidak', g['confidence']])
w = csv.writer(open(R + 'GT2_tabel_verifikasi.csv', 'w', newline='', encoding='utf-8-sig'))
w.writerow(['Video', 'ID', 'Kelas', 'Frame awal', 'Frame akhir', 'Detik', 'Zona asal', 'Zona akhir', 'Masuk L2', 'Keyakinan']); w.writerows(rows)
