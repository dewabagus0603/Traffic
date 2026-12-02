# Merge GT segments A/B per video, dedupe by shared track IDs, recompute zone sequence from tracks
import json, sys, collections, cv2, numpy as np
P = 'D:/06_Project/03_Pribadi/202611_CVSIG/_work/'
CFG = {'V1': ('PaOOhJ27NrA', 'zones_v1.json'), 'V2': ('-fiqBEPs49U', 'zones_v2.json')}
ORDER = ['TIMUR', 'SELATAN', 'BARAT', 'UTARA', 'KOTAK']
out = {}
for v, (vid, zf) in CFG.items():
    Z = {k: np.array(p, np.int32) for k, p in json.load(open(P + zf))['zones'].items()}
    def zone(x, y):
        for k in ORDER:
            if cv2.pointPolygonTest(Z[k], (float(x), float(y)), False) >= 0: return k
        return '-'
    T = collections.defaultdict(list)
    for f, tid, c, cf, x1, y1, x2, y2 in json.load(open(P + f'trk0_{vid}.json')): T[tid].append((f, (x1 + x2) / 2, y2))
    A = json.load(open(P + f'gt/gt_{v.lower()}_A.json')); B = json.load(open(P + f'gt/gt_{v.lower()}_B.json'))
    merged = [dict(a, src=[a['gid']]) for a in A]
    for b in B:
        hit = [m for m in merged if set(m['track_ids']) & set(b['track_ids'])]
        if hit:
            m = hit[0]; m['src'].append(b['gid'])
            m['track_ids'] = sorted(set(m['track_ids']) | set(b['track_ids']))
            m['last_frame'] = b['last_frame']
            if m['cls'] != b['cls']: m['CONFLICT_cls'] = [m['cls'], b['cls']]
            m['exit_zone_B'] = b['exit_zone']; m['origin_zone_B'] = b['origin_zone']
            m['notes'] += ' || B: ' + b['notes']
        else:
            merged.append(dict(b, src=[b['gid']]))
    for m in merged:
        pts = sorted(p for t in m['track_ids'] for p in T.get(t, []))
        zs = [zone(x, y) for f, x, y in pts]
        seq = [z for i, z in enumerate(zs) if z != '-' and (i == 0 or z != zs[i - 1])]
        seq = [z for i, z in enumerate(seq) if i == 0 or z != seq[i - 1]]
        m['auto_seq'] = '>'.join(seq); m['auto_f'] = [pts[0][0], pts[-1][0]] if pts else None
    out[v] = merged
    print('=====', v, len(merged))
    for m in merged:
        print(m['src'], m['cls'], m.get('CONFLICT_cls', ''), m['first_frame'], m['last_frame'], m['origin_zone'], '->', m['exit_zone'],
              ('| B:' + m.get('origin_zone_B', '') + '->' + m.get('exit_zone_B', '')) if 'exit_zone_B' in m else '', '| auto:', m['auto_seq'], m['auto_f'])
json.dump(out, open(P + 'gt/gt_merged_draft.json', 'w'), indent=1)
