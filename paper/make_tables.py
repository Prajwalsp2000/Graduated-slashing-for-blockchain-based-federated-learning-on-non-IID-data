"""Builds tables.tex from the result CSVs in ./results (re-run after any new experiment)."""
import glob
import csv, math, collections, os, glob

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, 'results')
NAMES = {'none': 'FedAvg (no defense)', 'sim_slash': 'Sim-slash ($\\theta{=}0$)', 'peer_slash': 'Peer-slash ($z{=}3.5$)',
         'flock_A': 'FLock-style A ($\\varepsilon{=}0.05,\\gamma{=}32$)', 'flock_B': 'FLock-style B ($\\varepsilon{=}0.1,\\gamma{=}8$)',
         'graduated_v1': 'Graduated (abs., $\\theta{=}0$)',
         'classaware_instant': 'Class-aware, instant ($\\zeta{=}1.5$)',
         'classaware_grad': 'Class-aware, graduated ($\\zeta{=}1.5$)',
         'classaware_instant_t': 'Class-aware, instant ($\\zeta{=}3$)',
         'classaware_grad_t': 'Class-aware, graduated ($\\zeta{=}3$, ours)'}
ORDER = list(NAMES)
SHORT = {'none': 'FedAvg', 'sim_slash': 'Sim-slash', 'graduated_v1': 'Graduated (abs.)',
         'classaware_grad': 'Ours ($\\zeta{=}1.5$)'}


def load(f, suffix=''):
    g = collections.defaultdict(list)
    for r in csv.DictReader(open(os.path.join(R, f))):
        g[(float(r['alpha']), r['method'] + suffix)].append(r)
    return g


def stat(rows, col):
    v = [float(r[col]) for r in rows if not math.isnan(float(r[col]))]
    if not v:
        return float('nan'), 0.0
    m = sum(v) / len(v)
    return m, (sum((x - m) ** 2 for x in v) / len(v)) ** .5


def cell(m, s, best=False, d=2):
    t = f"{m:.{d}f}\\,{{\\scriptsize$\\pm${s:.{d}f}}}"
    return f"\\textbf{{{t}}}" if best else t


main = load('main.csv')
main.update(load('main_tuned.csv', '_t'))
main.update(load('main_base_tuned.csv'))   # baselines re-run with thresholds chosen on seeds 100-102
main.update(load('fk_main_A_rule.csv', '_A'))
main.update(load('fk_main_B_lowest_fsr.csv', '_B'))
alphas = sorted({a for a, _ in main})
na = len(alphas)
hdr = " & ".join(f"$\\alpha{{=}}{a:g}$" for a in alphas)
out = []

# ---- Table I: label flipping, FSR and accuracy
fs = {(a, m): stat(main[(a, m)], 'false_slash') for a in alphas for m in ORDER}
ac = {(a, m): stat(main[(a, m)], 'test_acc') for a in alphas for m in ORDER}
out.append("\\begin{table*}[t]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{3.5pt}")
out.append("\\caption{Label-flipping attack on MNIST (5 seeds, mean\\,$\\pm$\\,std). False-slash rate (FSR, fraction of honest clients slashed; lower is better) and final test accuracy (higher is better). Bold: lowest FSR among slashing methods; accuracy differences are mostly within one standard deviation. $\\zeta{=}1.5$ was the initial setting, $\\zeta{=}3$ and the baseline thresholds were chosen on separate seeds (Sec.~\\ref{sec:setup}, Fig.~\\ref{fig:tradeoff}). FLock-style: our re-implementation; A is the highest-detection setting on the tuning seeds, B the lowest-FSR setting.}")
out.append("\\label{tab:main}")
out.append("\\begin{tabular}{l" + "c" * na + "c" * na + "}\n\\toprule")
out.append(f" & \\multicolumn{{{na}}}{{c}}{{False-slash rate}} & \\multicolumn{{{na}}}{{c}}{{Test accuracy}} \\\\")
out.append(f"\\cmidrule(lr){{2-{1 + na}}}\\cmidrule(lr){{{2 + na}-{1 + 2 * na}}}")
out.append("Method & " + hdr + " & " + hdr + " \\\\\n\\midrule")
for m in ORDER:
    row = [NAMES[m]]
    for a in alphas:
        best = m != 'none' and abs(fs[(a, m)][0] - min(fs[(a, k)][0] for k in ORDER if k != 'none')) < 1e-9
        row.append(cell(*fs[(a, m)], best=best))
    for a in alphas:
        row.append(cell(*ac[(a, m)], best=False, d=3))
    out.append(" & ".join(row) + " \\\\")
out.append("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

# ---- Table II: other attacks (ours zeta=3, baselines at tuned thresholds; FedAvg from the earlier runs of the same seeds)
SHORT2 = {'none': 'FedAvg', 'sim_slash': 'Sim-slash', 'graduated_v1': 'Graduated (abs.)', 'flock_A': 'FLock-style A',
          'flock_B': 'FLock-style B', 'classaware_grad': 'Ours ($\\zeta{=}3$)'}
out.append("\\begin{table*}[t]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{3.5pt}")
out.append("\\caption{Other attacks (MNIST, seeds 0--2, mean\\,$\\pm$\\,std). Our method uses $\\zeta{=}3$ and the baselines their tuned thresholds. PoiDet: fraction of poisoners slashed. FLock-style A: $\\varepsilon{=}0.05,\\gamma{=}32$; B: $\\varepsilon{=}0.1,\\gamma{=}8$ (not run for the lying-histogram attack, which FLock does not use histograms for).}\n\\label{tab:attacks}")
out.append("\\begin{tabular}{llcccccc}\n\\toprule")
out.append(" & & \\multicolumn{3}{c}{$\\alpha{=}0.1$} & \\multicolumn{3}{c}{$\\alpha{=}0.3$} \\\\")
out.append("\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}")
out.append("Attack & Method & FSR & PoiDet & Acc. & FSR & PoiDet & Acc. \\\\\n\\midrule")
atk = [('signflip', 'Sign-flip'), ('scaled', 'Scaled ($-5\\Delta$)'), ('lying_hist', 'Lying histogram')]
for k, (key, label) in enumerate(atk):
    new_g, old_g = load(f'att_{key}.csv'), load(f'{key}.csv')
    if key != 'lying_hist':
        new_g.update(load(f'fk_att_{key}_A_rule.csv', '_A')); new_g.update(load(f'fk_att_{key}_B_lowest_fsr.csv', '_B'))
    methods = ['none', 'sim_slash', 'graduated_v1'] + ([] if key == 'lying_hist' else ['flock_A', 'flock_B']) + ['classaware_grad']
    for j2, mth in enumerate(methods):
        src = old_g if mth == 'none' else new_g
        cells = []
        for a in (0.1, 0.3):
            rows = src[(a, mth)]
            if mth == 'none':
                cells += ['--', '--', cell(*stat(rows, 'test_acc'), d=3)]
            else:
                cells += [cell(*stat(rows, 'false_slash')), f"{stat(rows, 'detect_poison')[0]:.2f}", cell(*stat(rows, 'test_acc'), d=3)]
        out.append(f"{label if j2 == 0 else ''} & {SHORT2[mth]} & " + " & ".join(cells) + " \\\\")
    if k < len(atk) - 1:
        out.append("\\midrule")
out.append("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

# ---- Table III: free-rider reward share, label flip
out.append("\\begin{table}[t]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}")
out.append("\\caption{Share of total reward captured by the two free-riders (10\\% of clients), with rewards split by data size / by own-class improvement (label flipping, 5 seeds).}\n\\label{tab:reward}")
out.append("\\begin{tabular}{l" + "c" * na + "}\n\\toprule")
out.append("Method & " + hdr + " \\\\\n\\midrule")
names3 = dict(SHORT, classaware_grad_t='Ours ($\\zeta{=}3$)')
for m in ['none', 'sim_slash', 'graduated_v1', 'classaware_grad', 'classaware_grad_t']:
    row = [names3[m]]
    for a in alphas:
        s = stat(main[(a, m)], 'free_share_size')[0]
        c = stat(main[(a, m)], 'free_share_contrib')[0]
        row.append(f"{s:.2f}/{c:.2f}")
    out.append(" & ".join(row) + " \\\\")
out.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

# ---- Table IV: zeta tuning on seeds 100-102
tz = collections.defaultdict(dict)
for r in csv.DictReader(open(os.path.join(R, 'tune_zeta_console.csv'))):
    tz[float(r['zeta'])][float(r['alpha'])] = r
out.append("\\begin{table}[t]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}")
out.append("\\caption{Tuning $\\zeta$ for the class-aware graduated method on separate seeds 100--102 (label flipping). FSR at three skew levels, their mean, and PoiDet at $\\alpha{=}0.05$ (it is 1.00 at the other two levels for every $\\zeta$).}\n\\label{tab:zeta}")
out.append("\\begin{tabular}{lccccc}\n\\toprule\n$\\zeta$ & $\\alpha{=}0.05$ & $0.3$ & $1.0$ & Mean FSR & PoiDet$_{0.05}$ \\\\\n\\midrule")
for z in sorted(tz):
    v = tz[z]
    f = [float(v[a]['fsr']) for a in (0.05, 0.3, 1.0)]
    out.append(f"{z:g} & " + " & ".join(f"{x:.2f}" for x in f) + f" & {sum(f) / 3:.3f} & {float(v[0.05]['poi_det']):.2f} \\\\")
out.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")


# ---- Tables V, VI: contract gas
import json
G = json.load(open(os.path.join(R, 'gas_report.json')))
GS = json.load(open(os.path.join(R, 'gas_scaling.json')))
k = lambda x: f"{x / 1000:.0f}k"
g, nb = G['gas'], G['naive_baseline']
out.append("\\begin{table}[t]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}")
out.append(f"\\caption{{Gas cost of the contract operations ({G['scenario']['clients']} clients, {G['scenario']['rounds']} rounds; mean over rounds or clients). The naive baseline stores every client's score on-chain each round.}}\n\\label{{tab:gas}}")
out.append("\\begin{tabular}{lr}\n\\toprule\nOperation & Gas \\\\\n\\midrule")
out.append(f"Deploy (once) & {g['deploy'] / 1e6:.2f}M \\\\")
out.append(f"Register one client & {k(g['register_mean'])} \\\\")
out.append(f"Post a round (first / later rounds) & {k(g['postRound_first'])} / {k(g['postRound_mean_rounds2plus'])} \\\\")
out.append(f"Finalize a round (mean, range) & {k(g['finalize_mean_all'])} ({k(g['finalize_min'])}--{k(g['finalize_max'])}) \\\\")
out.append(f"Successful challenge & {k(g['challenge'])} \\\\")
out.append(f"Claim a reward & {k(g['claim_mean'])} \\\\")
out.append(f"Withdraw stake & {k(g['withdraw_mean'])} \\\\")
out.append("\\midrule")
out.append(f"\\textbf{{Total per round (post + finalize)}} & \\textbf{{{k(g['per_round_total_mean'])}}} \\\\")
out.append(f"Naive on-chain scores, per round & {k(nb['postRound_mean'])} \\\\")
out.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

out.append("\\begin{table}[t]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}")
out.append("\\caption{Gas per round against the number of clients (mean of 8 rounds with the same strike pattern as Table~\\ref{tab:gas}).}\n\\label{tab:gasscale}")
out.append("\\begin{tabular}{rrrrrr}\n\\toprule\nClients & Post & Finalize & Ours & Naive & Naive/ours \\\\\n\\midrule")
for r in GS:
    out.append(f"{r['clients']} & {k(r['post'])} & {k(r['finalize'])} & {k(r['ours_per_round'])} & {k(r['naive_per_round'])} & {r['ratio']:.1f} \\\\")
out.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")


# ---- Tables VII, VIII: CIFAR-10 (thresholds carried over unchanged from MNIST)
def load_plain(f):
    g = collections.defaultdict(list)
    for r in csv.DictReader(open(os.path.join(R, f))):
        g[float(r['alpha'])].append(r)
    return g
CF = load('cifar_main_slash.csv')
FA, FB = load_plain('cifar_main_flock_A.csv'), load_plain('cifar_main_flock_B.csv')
calphas = (0.05, 0.3, 1.0)
rows_c = [('none', 'FedAvg (no defense)'), ('sim_slash', 'Sim-slash ($\\theta{=}0$)'), ('peer_slash', 'Peer-slash ($z{=}3.5$)'),
          ('graduated_v1', 'Graduated (abs., $\\theta{=}0$)'), ('classaware_instant', 'Class-aware, instant ($\\zeta{=}3$)'),
          ('classaware_grad', 'Class-aware, graduated ($\\zeta{=}3$, ours)'), ('flock_A', 'FLock-style A ($\\varepsilon{=}0.05,\\gamma{=}32$)'),
          ('flock_B', 'FLock-style B ($\\varepsilon{=}0.1,\\gamma{=}8$)')]
out.append("\\begin{table*}[t]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{3.2pt}")
out.append("\\caption{CIFAR-10, label-flipping attack (3 seeds, mean\\,$\\pm$\\,std). All thresholds are those chosen on MNIST and were not re-tuned. FSR: honest clients slashed; PoiDet: poisoners slashed; Acc.: final test accuracy. A method that rarely flags anyone has a low FSR and a low PoiDet, so read the two together.}\n\\label{tab:cifar}")
out.append("\\begin{tabular}{l" + "ccc" * 3 + "}\n\\toprule")
out.append(" & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{$\\alpha{{=}}{a:g}$}}" for a in calphas) + " \\\\")
out.append("\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}")
out.append("Method & " + " & ".join(["FSR & PoiDet & Acc."] * 3) + " \\\\\n\\midrule")
for key, label in rows_c:
    cells = []
    for a in calphas:
        rws = FA[a] if key == 'flock_A' else FB[a] if key == 'flock_B' else CF[(a, key)]
        cells += ['--' if key == 'none' else cell(*stat(rws, 'false_slash')),
                  '--' if key == 'none' else f"{stat(rws, 'detect_poison')[0]:.2f}", cell(*stat(rws, 'test_acc'), d=3)]
    out.append(label + " & " + " & ".join(cells) + " \\\\")
out.append("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

zc = collections.defaultdict(list)
for fn in sorted(glob.glob(os.path.join(R, 'cifar_zeta_*.csv'))):
    for r in csv.DictReader(open(fn)):
        zc[(float(r['zeta']), float(r['alpha']))].append(r)
out.append("\\begin{table}[t]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}")
out.append("\\caption{Sensitivity of $\\zeta$ on CIFAR-10 (class-aware graduated, label flipping, separate seeds 100--102, mean). The main results use $\\zeta{=}3$.}\n\\label{tab:cifarzeta}")
out.append("\\begin{tabular}{lcccc}\n\\toprule\n & \\multicolumn{2}{c}{$\\alpha{=}0.05$} & \\multicolumn{2}{c}{$\\alpha{=}1.0$} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}")
out.append("$\\zeta$ & FSR & PoiDet & FSR & PoiDet \\\\\n\\midrule")
for z in (1.5, 3.0, 5.0):
    c = []
    for a in (0.05, 1.0):
        c += [f"{stat(zc[(z, a)], 'false_slash')[0]:.2f}", f"{stat(zc[(z, a)], 'detect_poison')[0]:.2f}"]
    out.append(f"{z:g} & " + " & ".join(c) + " \\\\")
out.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

import re
_txt = "\n".join(out)
# Tables folded into the running text to fit the 6-page limit (their numbers are quoted in main.tex).
for _lab in ("tab:zeta", "tab:gasscale", "tab:cifarzeta", "tab:reward"):
    _txt, _n = re.subn(r"\\begin\{table\*?\}\[[a-z]*\](?:(?!\\end\{table).)*?\\label\{%s\}.*?\\end\{table\*?\}\n?" % re.escape(_lab), "", _txt, flags=re.S)
    assert _n == 1, _lab
open(os.path.join(HERE, 'tables.tex'), 'w').write(_txt)
print("tables.tex written")
