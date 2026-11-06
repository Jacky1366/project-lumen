import json, collections
E = r'L:/LumenData/experiments/m6_base/20261105_run001/eval'
L = lambda p: json.load(open(p, encoding='utf-8'))
bs = L(E + '/blind_summary.json'); an = L(E + '/pairwise/analysis.json'); key = L(E + '/pairwise/key.json')
res = L(E + '/pairwise/page/results.json')['answers']; summ = L(E + '/summary.json')
V = L(r'L:/LumenData/characters/luna/runs/20261026_v01full001/eval/blind_summary.json')
out = {}
# per-angle blind (pilot): all 24 per cond, and among gate-passed
pa = collections.defaultdict(lambda: collections.Counter())
for v in bs['images'].values():
    for a in (v['angle'], 'all'):
        c = pa[(v['condition'], a)]; c['n'] += 1; c[v['label']] += 1
        if v['gate_pass']: c['gate_pass'] += 1; c['gate_pass_' + v['label']] += 1
out['pilot_blind_by_angle'] = {f'{c}|{a}': dict(x) for (c, a), x in sorted(pa.items())}
# v0.1 baseline per angle
out['v01_selected_by_angle_blind'] = V['selected_by_angle']
out['v01_stage3_by_angle'] = summ['baselines']['v01_full']['stage3_by_angle']
# cross-condition originals, no tie: who was picked older
imgs = key['images']; cond = {i['idx']: i['condition'] for i in imgs}
cross = collections.Counter()
for s in key['sequence']:
    if s['kind'] != 'orig': continue
    cl, cr = cond[s['l']], cond[s['r']]
    if cl == cr: continue
    ch = res[str(s['n'])]['choice']
    cross['n'] += 1
    if ch == 'tie': cross['tie'] += 1; continue
    older = cl if ch == 'left' else cr
    cross['older_' + older] += 1
nt = cross['n'] - cross['tie']
cross['B_younger_rate_no_tie'] = round(cross['older_D'] / nt, 4) if nt else None
out['cross_DB_originals'] = dict(cross)
# per-image: B images scoring below D mean / below every D
rk = an['bt']['ranking']; dm = an['condition_mean_bt']['main']['D']
Bs = [r['score'] for r in rk if r['condition'] == 'B']; Ds = [r['score'] for r in rk if r['condition'] == 'D']
out['B_images_below_D_mean'] = f'{sum(b < dm for b in Bs)}/{len(Bs)}'
out['BD_all_pairs_B_lower'] = round(sum(b < d for b in Bs for d in Ds) / (len(Bs) * len(Ds)), 4)
out['ranking_compact'] = [(r['rank'], r['condition'], r['angle'], r['score'], r['est_age']) for r in rk]
json.dump(out, open(E + '/step4_numbers.json', 'w', encoding='utf-8', newline=''), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
