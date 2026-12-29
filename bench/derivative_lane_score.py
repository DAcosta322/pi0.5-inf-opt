"""Score the derivative policy's lane samples (scripts/r1_sample_derivative_lane.py) with its two fallbacks, as the engine applies them
(DerivativeLane.call_or_full), 2026-12-17. The rule for i7 is in results/REPORT.md (written 15:50, amended 15:55: A17 is the fallback).
  python bench/derivative_lane_score.py results/r1_lane_i7                                       dev: every limit, and the rule's choice
  python bench/derivative_lane_score.py results/r1_test6_lane_i7 --ref results/r1_test6 --fallback results/r1_test6_a17/cand__*.npz --limits 1.85
Arms: clean (from the bridge file), bridge = both frames changed, news = only the newest frame changed (clean frames taken from the bridge file).
Fallback when the image change > 0.05 or the correction size (sqrt sum over 8x8 of (raw delta / seed_std)^2) > limit.
The size uses the engine's fixed scale (results/derivative_size_sd.json), whatever --ref is.
Rule on dev: largest limit with every R1 row passing in all three arms and every shift bound <= 0.045. A held-out set: every row passes.

2026-12-19, the scene arms (pi05_train/train_bridge.scene_pairs), scored when their files exist:
  jump   <prefix>_jump_s*.npz: the earlier frame 7 steps back; reference, null and fallback are R1's clean samples (--ref, --fallback)
  paste  <prefix>_paste_s*.npz: something pasted into the newest frame; its own frame set (--paste-ref, --paste-fallback)
(--scene-prefix: the jump and paste files under another prefix, e.g. the 512-frame arms of the amendment of 13:05)
and a third fallback, scene (derivative_rules.scene_stat of the frame's per-patch change of SigLIP's states > limit), with --scene-stats and
--scene-limits. Its rule, written before the data (results/REPORT.md): the statistic and limit with the fewest extra fallbacks on clean
frames for which every R1 row passes in every arm and every shift bound is <= 0.045, at the size limit already chosen (--limits 1.85).
--json: every cell as data."""
import argparse
import glob
import json
import pathlib
import sys

import numpy as np

R = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from bench.derivative_score import load
from pi05_vllm.derivative_rules import SCENE_STATS, scene_stat
from pi05_vllm.openpi_compat import load_norm_stats
from scripts import dist_gate as g
p = argparse.ArgumentParser()
p.add_argument('prefix')
p.add_argument('--ref', default=str(R / 'results/r1_dev'))
p.add_argument('--fallback', default=(glob.glob(str(R / 'results/r1_dev_a17_h/cand__*.npz')) or [''])[0])
p.add_argument('--limits', default='inf,3.58,2.69,1.85,1.34')
p.add_argument('--max-change', type=float, default=0.05)
p.add_argument('--size-sd', default=str(R / 'results/derivative_size_sd.json'), help="the engine's fixed scale (dev's seed_std), whatever --ref is")
p.add_argument('--paste-ref', default='', help='ref__ and null__ of the paste frame set (scripts/r1_sample.py --kinds paste --no-clean)')
p.add_argument('--paste-fallback', default='', help='the fallback (A17) on the paste frame set')
p.add_argument('--scene-stats', default='', help=f'comma list of {SCENE_STATS}; empty: no scene fallback')
p.add_argument('--scene-limits', default='inf', help="comma list of limits, or pNN entries: that percentile of the statistic on the clean frames")
p.add_argument('--scene-from', default='', help='dh and h1n for arms whose files lack them (samples before 2026-12-19): <prefix>_<arm>_s*.npz of '
               'a one-sample lane pass over the same frames (--samples 1; the change of the states depends on the images only), by index')
p.add_argument('--arms', default='', help='only these arms (comma list of bridge, news, jump, paste)')
p.add_argument('--scene-prefix', default='', help='the jump and paste files under this prefix instead of prefix (512-frame arms, 2026-12-19)')
p.add_argument('--reps', type=int, default=1000)
p.add_argument('--json', default='')
a = p.parse_args()


def refs(d, fb):
    return tuple(g.load_robot(next(pathlib.Path(d).glob(f'{k}__*.npz'))) for k in ('ref', 'null')) + (g.load_robot(fb),)


main = refs(a.ref, a.fallback)
st = load_norm_stats(R / 'checkpoints/pi05_droid_vllm/norm_stats.json')['actions']
pad = len(st.q01) - 8
raw = lambda x: st.unnormalize(np.pad(x.astype(np.float64), [(0, 0)] * (x.ndim - 1) + [(0, pad)]))[..., :8]
ssd = np.asarray(json.load(open(a.size_sd))['sd'], np.float64)
first = load(a.prefix + '_bridge')
fk = first['kind'].astype(str) == 'clean'
arms = {'bridge': (first, main)}
if glob.glob(a.prefix + '_news_s*.npz'):
    z = load(a.prefix + '_news')
    arms['news'] = ({q: np.concatenate([first[q][fk], z[q][z['kind'].astype(str) != 'clean']]) for q in z if q in first}, main)
sp = a.scene_prefix or a.prefix
if glob.glob(sp + '_jump_s*.npz'):
    arms['jump'] = (load(sp + '_jump'), main)
if glob.glob(sp + '_paste_s*.npz'):
    if not (a.paste_ref and a.paste_fallback):
        raise SystemExit('paste samples found: give --paste-ref and --paste-fallback')
    arms['paste'] = (load(sp + '_paste'), refs(a.paste_ref, a.paste_fallback))
    if len(arms['paste'][1][0]) != len(arms['paste'][0]['index']) or arms['paste'][0]['index'].max() >= len(arms['paste'][1][0]):
        raise SystemExit(f"paste: {len(arms['paste'][0]['index'])} lane frames against {len(arms['paste'][1][0])} reference frames")
if a.arms:
    arms = {k: v for k, v in arms.items() if k in a.arms.split(',')}
print('fallback', pathlib.Path(a.fallback).name, main[2].shape, '| frames', {k: (int((v[0]['kind'].astype(str) == 'clean').sum()),
      int((v[0]['kind'].astype(str) != 'clean').sum())) for k, v in arms.items()}, flush=True)
stats = [s for s in a.scene_stats.split(',') if s]
if a.scene_from:
    for arm, (z, _) in arms.items():
        if 'dh' in z:
            continue
        src = [load(a.scene_from + '_' + x) for x in ((arm, 'bridge') if arm == 'news' else (arm,))]
        got = {}
        for q in src:  # news: its clean frames are the bridge file's
            for k, i in enumerate(q['index']):
                got.setdefault(int(i), (q['dh'][k], q['h1n'][k], str(q['kind'][k])))
        miss = [int(i) for i in z['index'] if int(i) not in got]
        bad = [int(i) for i, kd in zip(z['index'], z['kind'].astype(str)) if int(i) in got and got[int(i)][2] != kd]
        if miss or bad:
            raise SystemExit(f'--scene-from {a.scene_from}: arm {arm}: {len(miss)} frames missing, {len(bad)} of another kind')
        z['dh'] = np.stack([got[int(i)][0] for i in z['index']])
        z['h1n'] = np.stack([got[int(i)][1] for i in z['index']])
if stats and any('dh' not in z for z, _ in arms.values()):
    raise SystemExit('--scene-stats needs samples with dh and h1n (scripts/r1_sample_derivative_lane.py since 2026-12-19)')
combos = [(lim, None, float('inf')) for lim in (float(x) for x in a.limits.split(','))]
def scene_limit(stat, spec):
    """A number, or pNN: the NNth percentile of the statistic on the clean frames of the bridge file."""
    if not spec.startswith('p'):
        return float(spec)
    z = arms['bridge'][0]
    c = z['kind'].astype(str) == 'clean'
    return float(np.percentile([scene_stat(d, h, stat) for d, h in zip(z['dh'][c], z['h1n'][c])], float(spec[1:])))


if stats:
    combos = [(lim, s, scene_limit(s, sl)) for lim, _, _ in combos for s in stats for sl in a.scene_limits.split(',')]
ok, out = {}, []
for lim, sname, slim in combos:
    good, passes, cells, extra = True, True, [], []
    for arm, (z, (ref, null, F)) in arms.items():
        i, ep, clean = z['index'], z['episode'], z['kind'].astype(str) == 'clean'
        y = raw(z['base'] + z['lin1'])
        size = np.sqrt(((z['lin1'][:, :, :8, :8] / ssd) ** 2).sum((2, 3)))
        use = (z['change'] > a.max_change)[:, None] | (size > lim)
        if sname is not None:
            sc = np.asarray([scene_stat(d, h, sname) for d, h in zip(z['dh'], z['h1n'])])
            more = (sc > slim)[:, None] & ~use
            use = use | more
            extra.append((arm, float(more[clean].mean()) if clean.any() else float('nan')))
        o = np.where(use[:, :, None, None], F[i], y)
        for m, s in ((('clean', clean), (arm, ~clean)) if arm == 'bridge' else ((arm, ~clean if arm == 'news' else np.ones_like(clean)),)):
            if not s.any():
                continue
            r = g.evaluate(ref[i][s], o[s], ep[s], null=null[i][s], reps=a.reps)['rows']
            b = r['mean_shift']['bound']
            k = max(b, key=lambda q: b[q])
            bad = [x for x, v in r.items() if not v['pass']]
            good &= not bad and b[k] <= 0.045
            passes &= not bad
            cells.append(f"{m} fb {use[s].mean():5.1%} shift {k} {b[k]:.3f} e {r['energy_mean']['bound']:.4f}/{r['energy_p95']['bound']:.3f} "
                         f"ooc {r['out_of_cloud_excess_points']['bound']:+.2f} spr {r['spread_ratio']['interval']} {'PASS' if not bad else bad}")
            out.append({'size_limit': lim, 'scene_stat': sname, 'scene_limit': slim, 'arm': m, 'fallback': float(use[s].mean()),
                        'shift_key': k, 'shift_bound': float(b[k]), 'failed_rows': bad})
    key = (lim, sname, slim)
    ok[key] = good
    clean_extra = dict(extra).get('bridge', float('nan'))
    print(f'size>{lim:<5}' + (f' scene {sname}>{slim:<6} (extra fallbacks on clean frames {clean_extra:.1%})' if sname else '') +
          f' R1, all arms: {"PASS" if passes else "FAIL"}; dev rule (also shift <= 0.045): {"QUALIFIES" if good else "no"}\n   ' + '\n   '.join(cells), flush=True)
    if sname:
        out.append({'size_limit': lim, 'scene_stat': sname, 'scene_limit': slim, 'clean_extra': clean_extra, 'qualifies': bool(good)})
pick = [k for k, v in ok.items() if v]
if stats:
    best = min(pick, key=lambda k: next(x['clean_extra'] for x in out if 'clean_extra' in x and (x['size_limit'], x['scene_stat'], x['scene_limit']) == k)) if pick else None
    print('scene rule\'s choice (size limit, statistic, limit):', best if best else 'none qualifies')
else:
    print('dev rule\'s limit:', max(k[0] for k in pick) if pick else 'none qualifies')
if a.json:
    pathlib.Path(a.json).write_text(json.dumps(out, indent=1))
