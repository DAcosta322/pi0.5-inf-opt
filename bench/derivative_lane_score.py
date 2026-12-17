"""Score the derivative policy's lane samples (scripts/r1_sample_derivative_lane.py) with its two fallbacks, as the engine applies them
(DerivativeLane.call_or_full), 2026-12-17. The rule for i7 is in results/REPORT.md (written 15:50, amended 15:55: A17 is the fallback).
  python bench/derivative_lane_score.py results/r1_lane_i7                                       dev: every limit, and the rule's choice
  python bench/derivative_lane_score.py results/r1_test6_lane_i7 --ref results/r1_test6 --fallback results/r1_test6_a17/cand__*.npz --limits 1.85
Arms: clean (from the bridge file), bridge = both frames changed, news = only the newest frame changed (clean frames taken from the bridge file).
Fallback when the image change > 0.05 or the correction size (sqrt sum over 8x8 of (raw delta / seed_std)^2) > limit.
The size uses the engine's fixed scale (results/derivative_size_sd.json), whatever --ref is.
Rule on dev: largest limit with every R1 row passing in all three arms and every shift bound <= 0.045. A held-out set: every row passes."""
import sys, glob, pathlib, argparse, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
from bench.derivative_score import load
from pi05_vllm.openpi_compat import load_norm_stats
from scripts import dist_gate as g
p = argparse.ArgumentParser()
p.add_argument('prefix')
p.add_argument('--ref', default=str(R / 'results/r1_dev'))
p.add_argument('--fallback', default=glob.glob(str(R / 'results/r1_dev_a17_h/cand__*.npz'))[0])
p.add_argument('--limits', default='inf,3.58,2.69,1.85,1.34')
p.add_argument('--max-change', type=float, default=0.05)
p.add_argument('--size-sd', default=str(R / 'results/derivative_size_sd.json'), help="the engine's fixed scale (dev's seed_std), whatever --ref is")
a = p.parse_args()
ref, null = (g.load_robot(next(pathlib.Path(a.ref).glob(f'{k}__*.npz'))) for k in ('ref', 'null'))
F = g.load_robot(a.fallback)
st = load_norm_stats(R / 'checkpoints/pi05_droid_vllm/norm_stats.json')['actions']; pad = len(st.q01) - 8
raw = lambda x: st.unnormalize(np.pad(x.astype(np.float64), [(0, 0)] * (x.ndim - 1) + [(0, pad)]))[..., :8]
import json; ssd = np.asarray(json.load(open(a.size_sd))['sd'], np.float64)
first = load(a.prefix + '_bridge'); fk = first['kind'].astype(str) == 'clean'
arms = {'bridge': first}
if glob.glob(a.prefix + '_news_s*.npz'):
    z = load(a.prefix + '_news'); arms['news'] = {q: np.concatenate([first[q][fk], z[q][z['kind'].astype(str) != 'clean']]) for q in z}
print('fallback', pathlib.Path(a.fallback).name, F.shape, '| frames', {k: (int((v['kind'].astype(str) == 'clean').sum()), int((v['kind'].astype(str) != 'clean').sum())) for k, v in arms.items()}, flush=True)
ok = {}
for lim in (float(x) for x in a.limits.split(',')):
    good, passes, cells = True, True, []
    for arm, z in arms.items():
        i, ep, clean = z['index'], z['episode'], z['kind'].astype(str) == 'clean'
        y = raw(z['base'] + z['lin1']); size = np.sqrt(((z['lin1'][:, :, :8, :8] / ssd) ** 2).sum((2, 3)))
        use = (z['change'] > a.max_change)[:, None] | (size > lim)
        out = np.where(use[:, :, None, None], F[i], y)
        for m, s in ((('clean', clean), (arm, ~clean)) if arm == 'bridge' else ((arm, ~clean),)):
            r = g.evaluate(ref[i][s], out[s], ep[s], null=null[i][s], reps=1000)['rows']
            b = r['mean_shift']['bound']; k = max(b, key=lambda q: b[q]); bad = [x for x, v in r.items() if not v['pass']]
            good &= not bad and b[k] <= 0.045
            passes &= not bad
            cells.append(f"{m} fb {use[s].mean():5.1%} shift {k} {b[k]:.3f} e {r['energy_mean']['bound']:.4f}/{r['energy_p95']['bound']:.3f} "
                         f"ooc {r['out_of_cloud_excess_points']['bound']:+.2f} spr {r['spread_ratio']['interval']} {'PASS' if not bad else bad}")
    ok[lim] = good
    print(f'size>{lim:<5} R1, all arms: {"PASS" if passes else "FAIL"}; dev rule (also shift <= 0.045): {"QUALIFIES" if good else "no"}\n   ' + '\n   '.join(cells), flush=True)
pick = [l for l, v in ok.items() if v]
print('dev rule\'s limit:', max(pick) if pick else 'none qualifies')
