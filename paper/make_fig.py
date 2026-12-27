"""Trade-off figure: mean false-slash rate vs mean poisoner detection for every threshold tried (tuning seeds)."""
import glob, os, csv, collections
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, 'results')
pts = collections.defaultdict(lambda: collections.defaultdict(list))   # method -> param -> [(fsr, det)]
for f in sorted(glob.glob(os.path.join(R, 'tb_*.csv'))):
    for r in csv.DictReader(open(f)):
        m = r['method']
        p = float(r['cos_thr_sim']) if m == 'sim_slash' else float(r['cos_thr_v1']) if m == 'graduated_v1' else float(r['z_peer'])
        pts[m][p].append((float(r['false_slash']), float(r['detect_poison'])))
ours = collections.defaultdict(list)
for r in csv.DictReader(open(os.path.join(R, 'tune_zeta_console.csv'))):
    ours[float(r['zeta'])].append((float(r['fsr']), float(r['poi_det'])))

def mean(v): return sum(v) / len(v)
style = {'sim_slash': ('s', 'Sim-slash ($\\theta$)', '#1f77b4'), 'peer_slash': ('^', 'Peer-slash ($z$)', '#2ca02c'),
         'graduated_v1': ('D', 'Graduated, abs. ($\\theta$)', '#ff7f0e')}
fig, ax = plt.subplots(figsize=(3.4, 2.7))
for m, (mk, lab, c) in style.items():
    xs, ys, ps = [], [], []
    for p in sorted(pts[m]):
        xs.append(mean([a for a, _ in pts[m][p]])); ys.append(mean([b for _, b in pts[m][p]])); ps.append(p)
    ax.plot(xs, ys, marker=mk, ms=4, lw=0.8, color=c, label=lab)
    for x, y, p in zip(xs, ys, ps):
        ax.annotate(f"{p:g}", (x, y), textcoords='offset points', xytext=(3, -8), fontsize=5, color=c)
zs = sorted(ours)
xs = [mean([a for a, _ in ours[z]]) for z in zs]; ys = [mean([b for _, b in ours[z]]) for z in zs]
ax.plot(xs, ys, marker='o', ms=4.5, lw=1.2, color='k', label='Class-aware grad. ($\\zeta$)')
for x, y, z in zip(xs, ys, zs):
    if z in (1.0, 3.0):
        ax.annotate(f"$\\zeta$={z:g}", (x, y), textcoords='offset points', xytext=(-6, 6), fontsize=5.5, color='k')
fk = collections.defaultdict(list)
for fn in sorted(glob.glob(os.path.join(R, 'fk_tune_*.csv'))):
    for r in csv.DictReader(open(fn)):
        fk[(float(r['flock_eps']), float(r['flock_gamma']))].append((float(r['false_slash']), float(r['detect_poison'])))
fx = [mean([a for a, _ in v]) for v in fk.values()]; fy = [mean([b for _, b in v]) for v in fk.values()]
ax.scatter(fx, fy, marker='x', s=16, color='#9467bd', lw=0.9, label='FLock-style ($\\varepsilon$/$\\gamma$)', zorder=3)
for (e, g), x, y in zip(fk.keys(), fx, fy):
    ax.annotate(f"{e:g}/{g:g}", (x, y), textcoords='offset points', xytext=(2, 3), fontsize=4.5, color='#9467bd')
ax.axhline(0.95, color='gray', ls='--', lw=0.7)
ax.text(0.775, 0.955, 'selection\nthreshold', fontsize=5, color='gray', ha='right', va='bottom')
ax.set_xlabel('Mean false-slash rate (lower is better)', fontsize=7)
ax.set_ylabel('Mean poisoner detection', fontsize=7)
ax.set_xlim(-0.02, 0.78); ax.set_ylim(-0.02, 1.05)
ax.tick_params(labelsize=6); ax.legend(fontsize=5.5, loc='lower right', frameon=True)
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'fig_tradeoff.pdf')); fig.savefig(os.path.join(HERE, 'fig_tradeoff.png'), dpi=160)
print('figure written')
