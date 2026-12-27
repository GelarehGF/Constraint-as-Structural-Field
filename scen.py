#!/usr/bin/env python3
"""SCEN v18. Run python scen.py in an empty folder. See --help for options.

The embedded inputs are coded observations and decisions, not a model for
coding new interviews. The optional source check repeats lexical screening.
All analysis and rendering functions live in this file. No network access.
"""
import argparse
import csv
import hashlib
import itertools
import math
import random
import re
import statistics as st
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import docx
import numpy as np
import pypdfium2 as pdf
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_grid(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def inventory(root):
    """Apply recorded human decisions. Shared assignments stay as one row."""
    T, D = root / "Tables", root / "Data"
    mat = [dict(Source=e, Guest=g) for e,g,*_ in EPISODES]
    roster = {x['Source']:x['Guest'] for x in mat}
    labels = {key:(level,label) for key,level,label,_ in CODEBOOK}
    def row(rec):
        i,e,k,role,ev = rec
        level,label = labels[k]
        return dict(ID=i, Episode=e, Level=level, Category=k[:2], Pattern=k,
                    Label=label, Actor=ACTORS[role], Parent_evidence={'D':'Direct','I':'Indirect'}[ev],
                    Guest=roster[e], Pre_review_actor=ACTORS[role])
    orig = [row(r) for r in RETAINED]
    for r in orig:
        if r['ID'] in ROLE_EDITS:
            r['Actor'] = ACTORS[ROLE_EDITS[r['ID']]]
    prior = orig + [row(r) for r in SUPPLEMENT]
    frozen = []
    for r in prior:
        k = r['ID']
        if k not in AUDIT_EDITS:
            frozen.append(r.copy())
        elif AUDIT_EDITS[k]:
            pattern,role = AUDIT_EDITS[k]
            revised = row((k,r['Episode'],pattern,role,'D'))
            revised['Pre_review_actor'] = r['Pre_review_actor']
            frozen.append(revised)
    previous = frozen + [row(r) for r in COVERAGE]
    a = [r for r in previous if r['ID'] != 'COV012']
    for r in a:
        r['Pattern_support_override'] = 'Indirect' if r['ID']=='IF135' else ''
    assert [len(x) for x in (PROPOSALS,orig,prior,frozen,previous,a)] == [223,207,224,218,233,232]
    assert len({(r['Episode'],r['Pattern']) for r in a}) == 232
    eps = sorted({r['Episode'] for r in a})
    save(D/'SCEN_Master_232.csv',a)
    write_grid(D/'Codebook.csv',['Pattern','Level','Label','Boundary'],CODEBOOK)
    write_grid(D/'Review_flow.csv',['ID','Episode','Original','Evidence','Decision'],PROPOSALS)
    write_grid(D/'Audit.csv',['ID','Before','After','Original role','Final role'],
               [[r['ID'],r['Pattern'],AUDIT_EDITS[r['ID']][0] if AUDIT_EDITS[r['ID']] else 'Exclude',
                 r['Actor'],ACTORS[AUDIT_EDITS[r['ID']][1]] if AUDIT_EDITS[r['ID']] else '']
                for r in prior if r['ID'] in AUDIT_EDITS])
    return a,mat,orig,prior,frozen,previous,eps


def proposal_agreement(root):
    """Anonymous episode-level joint counts, in original bootstrap order."""
    g = {i:[c.get(k,0) for k in ('AA','AD','DA','DD')] for i,c in enumerate(FIRST_CLUSTERS)}
    def metrics(rows):
        a, b, c, d = map(sum, zip(*rows))
        n = a + b + c + d
        po = (a + d) / n
        p = (2 * a + b + c) / (2 * n)

        def adj(pe):
            return (po - pe) / (1 - pe) if pe < 1 else None
        return (po, adj(p * (1 - p)), adj(2 * p * (1 - p)), adj(((a + b) * (a + c) + (d + b) * (d + c)) / n ** 2), 2 * a / (2 * a + b + c), 2 * d / (2 * d + b + c) if d + b + c else None)
    rng = random.Random(20261225)
    out = []
    for label, pt, samples in zip(['Observed agreement', 'AC1 (three response options)', 'AC1 (two observed options)', 'Cohen kappa', 'Approve specific', 'Disapprove specific'], metrics(g.values()), zip(*(metrics(rng.choices(list(g.values()), k=len(g))) for i in range(10000)))):
        w = sorted((x for x in samples if x is not None))
        assert len(w) == 10000
        out.append(dict(Statistic=label, Estimate=pt, Lower95=w[249], Upper95=w[9749]))
    with open(root / 'Tables/Agreement_223.csv', 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=out[0])
        w.writeheader()
        w.writerows(out)

    return [sum(t) for t in zip(*g.values())]


def actor_agreement(root):
    """Preserve both decision and role dependence within each episode."""
    roles = list(ACTORS.values())
    A, B, E = ({}, {}, {})
    for e, cluster in enumerate(SECOND_CLUSTERS):
        E[e] = []
        for key, count in cluster.items():
            for _ in range(count):
                i = len(A)
                E[e].append(i)
                for j, file in enumerate((A, B)):
                    file[i] = {'D': {'A': 'Approve', 'D': 'Disapprove'}[key[j]], 'C': ACTORS[key[j + 2]]}
    pre = [dict(A_Recommended_actor=A[i]['C'], B_Recommended_actor=B[i]['C']) for i in A]
    O = list(A)
    T = root / 'Tables'
    save(T / 'Actor_cross_tab.csv', [{'A_by_B': k, **{l: sum((r['A_Recommended_actor'] == k and r['B_Recommended_actor'] == l for r in pre)) for l in roles}} for k in roles])
    from math import nan

    def calc(M, K):
        n = sum(M.values())
        x = Counter()
        y = Counter()
        m = 0
        for (a, b), v in M.items():
            x[a] += v
            y[b] += v
            m += v * (a == b)
        po = m / n
        pe = sum((x[z] * y[z] for z in x)) / n ** 2
        p = [(x[z] + y[z]) / (2 * n) for z in x.keys() | y.keys()]
        g = sum((z * (1 - z) for z in p)) / (K - 1)
        return [po, (po - pe) / (1 - pe) if pe < 1 else nan, (po - g) / (1 - g)] + [2 * M[z, z] / (x[z] + y[z]) if x[z] + y[z] else nan for z in ['Approve', 'Disapprove']]

    def calc2(I):
        m = Counter(((A[i]['D'], B[i]['D']) for i in I))
        return calc(m, 2) + [calc(m, 3)[2]] + calc(Counter(((A[i]['C'], B[i]['C']) for i in I)), 8)[:3]
    rng = random.Random(20261227)
    samples = list(zip(*(calc2(list(itertools.chain.from_iterable(rng.choices(list(E.values()), k=72)))) for _ in range(10000))))
    stats = []
    for name, v, l in zip(['Decision agreement', 'Decision kappa', 'Decision AC1 (2)', 'Approval specific', 'Rejection specific', 'Decision AC1 (3)', 'Role agreement', 'Role kappa', 'Role AC1 (8)'], calc2(O), samples):
        t = sorted((x for x in l if x == x))
        stats.append([name, round(v, 5), round(t[int(len(t) * 0.025)], 5), round(t[int(len(t) * 0.975)], 5), len(t)])
    save(T / 'Agreement.csv', [dict(zip(['Metric', 'Value', 'Lower95', 'Upper95', 'Valid_resamples'], x)) for x in stats])
    return [sum((A[i]['D'][0] + B[i]['D'][0] == pair for i in A)) for pair in ['AA', 'AD', 'DA', 'DD']]


def frequency_tests(base,a):
    """Cluster bootstrap, exact McNemar tests, Holm and all 2**16 guest selections."""
    T = base / 'Tables'

    def save(f, h, rows):
        write_grid(T / (f + '.csv'), h, rows)
    e = read(base / 'Data/SCEN_Episodes_118_Final.csv')
    ids = [r['Source'] for r in e]
    code = 'HC FI SC MI NO MC MD'.split()
    assert len(set(ids)) == len(e) == 118 and len(a) == len({(r['Episode'], r['Pattern']) for r in a}) == 232
    X = np.array([[int(r[k]) > 0 for k in code] for r in e], dtype=int)
    assert {(ids[i], code[j]) for i, j in zip(*np.where(X))} == {(r['Episode'], r['Category']) for r in a}
    assert X.sum() == 163 and X.any(1).sum() == 83
    pairs = np.array([[ids.index(t) for t in pair] for pair in REPEATS])
    ind = sorted(set(range(118)) - set(pairs.flatten()))
    blocks = [[i] for i in ind] + pairs.tolist()
    rng = np.random.default_rng(20261226)

    def boot(blocks):
        sizes = np.array(list(map(len, blocks)))
        b = np.array([X[z].sum(0) for z in blocks])
        w = rng.multinomial(len(b), np.full(len(b), 1 / len(b)), 10000)
        return np.percentile(100 * (w @ b) / (w @ sizes)[:, None], [2.5, 97.5], axis=0).T
    ci = boot([[i] for i in range(118)])
    cig = boot(blocks)
    save('Intervals', ['Category', 'Count', 'Percent', 'Low', 'High', 'Guest_low', 'Guest_high'], [[k, int(X[:, i].sum()), X[:, i].mean() * 100, *ci[i], *cig[i]] for i, k in enumerate(code)])

    def qparts(x):
        r = x.sum(1)
        return np.column_stack((x, r * (7 - r)))

    def qstat(b):
        c = b[:, :7]
        q = 6 * (7 * (c * c).sum(1) - c.sum(1) ** 2) / b[:, 7]
        return (q, np.exp(-q / 2) * (1 + q / 2 + q * q / 8))
    ix = np.arange(65536)[:, None] >> np.arange(16) & 1

    def sums(b):
        return b[ind].sum(0) + b[pairs[:, 0]].sum(0) + ix @ (b[pairs[:, 1]] - b[pairs[:, 0]])
    b = qparts(X)
    q, p = qstat(b.sum(0)[None])
    qs, ps = qstat(sums(b))
    save('Cochran_Q', ['Design', 'Q', 'df', 'p'], [['Full', q[0], 6, p[0]], ['Min Q, one per repeat', qs.min(), 6, ps.max()], ['Max Q, one per repeat', qs.max(), 6, ps.min()]])
    ij = list(itertools.combinations(range(7), 2))

    def exact(n, k):
        return min(1, 2 * sum((math.comb(n, h) for h in range(k + 1))) / 2 ** n)
    lookup = np.zeros((119, 119))
    for n in range(119):
        for k in range(n // 2 + 1):
            lookup[n, k] = exact(n, k)

    def paired(X):
        dif = np.column_stack([X[:, i] - X[:, j] for i, j in ij])
        aa = np.vstack([(dif > 0).sum(0), sums((dif > 0).astype(int))])
        bb = np.vstack([(dif < 0).sum(0), sums((dif < 0).astype(int))])
        raw = lookup[aa + bb, np.minimum(aa, bb)]
        o = np.argsort(raw, axis=1)
        s = np.take_along_axis(raw, o, 1)
        adj = np.take_along_axis(np.minimum(1, np.maximum.accumulate(s * np.arange(21, 0, -1), axis=1)), np.argsort(o, axis=1), 1)
        return (aa, bb, raw, adj)
    aa, bb, raw, adj = paired(X)
    out = []
    for h, (i, j) in enumerate(ij):
        z = adj[1:, h]
        out.append([code[i], code[j], int(X[:, i] @ X[:, j]), aa[0, h], bb[0, h], 100 * (aa[0, h] - bb[0, h]) / 118, raw[0, h], adj[0, h], z.min(), z.max(), int((z <= 0.05).sum())])
    save('McNemar_Holm', ['A', 'B', 'Both', 'A_only', 'B_only', 'Diff_pp', 'Raw', 'Holm', 'Min_Holm_removing_repeats', 'Max_Holm_removing_repeats', 'Selections_significant'], out)
    if 'S104' in ids:
        X[ids.index('S104'), code.index('FI')] = 1
        included_holm = paired(X)[3][0, ij.index((1, 4))]
        write_grid(T / 'Boundary.csv', ['Sample', 'FI vs NO Holm p'], [['Final', adj[0, ij.index((1, 4))]], ['Include COV012', included_holm]])


def analyse(root):
    """RQ1 to RQ3, information gain, held-out prediction and sensitivity checks."""
    D, T = (root / 'Data', root / 'Tables')
    a, mat, orig, prior, frozen, previous, eps = inventory(root)
    for t in mat:
        for k in 'MI MC HC SC NO FI MD'.split():
            t[k] = max([2 if r['Parent_evidence'] == 'Direct' else 1 for r in a if r['Episode'] == t['Source'] and r['Category'] == k] or [0])
    roles = ['Venture', 'Entrepreneur', 'Community or ecosystem', 'Customer or service user', 'Household', 'Partner or supplier', 'Multiple actors', 'Insufficient evidence']
    cats = 'MI MC HC SC NO FI MD'.split()

    def groups(R, k):
        d = defaultdict(list)
        for r in R:
            d[r[k]].append(r)
        return d
    single = lambda r: r['Actor'] not in ['Insufficient evidence', 'Multiple actors']

    def div(L, n=2, rep=1, comb=False):
        g = [l for l in groups(L, 'Pattern').values() if len(l) >= n]
        return (sum((sum((v >= rep for v in Counter(('Venture' if comb and r['Actor'] == 'Entrepreneur' else r['Actor'] for r in l if single(r))).values())) >= 2 for l in g)), len(g))
    J = [r for r in a if single(r)]
    keys = [None, 'Level', 'Category', 'Pattern']

    def fit(rows):
        g = {k: defaultdict(Counter) for k in keys}
        for r in rows:
            for k in keys:
                g[k][r.get(k)][r['Actor']] += 1
        return g

    def entropy(c):
        return sum((-v / c.total() * math.log2(v / c.total()) for v in c.values()))

    def measures(rows):
        g = fit(rows)
        return [(sum((max(c.values()) for c in m.values())), sum((c.total() * entropy(c) for c in m.values())) / len(rows)) for m in g.values()]

    def predict(R, field):
        out = []
        for e, L in groups(R, field).items():
            g = fit([z for z in R if z[field] != e])
            for r in L:
                for j, k in enumerate(keys):
                    counts = [g[t][r.get(t)] for t in keys[:j + 1][::-1]]
                    pred = min(counts[-1], key=lambda x: tuple((-c[x] for c in counts)) + (x,))
                    out.append((r['Episode'], j, pred == r['Actor'], not counts[0], r['ID'], pred, r['Actor']))
        return out

    def counts(rows):
        return {k: sum((r['Actor'] == k for r in rows)) for k in roles}

    def summary(k, keys):
        g = groups(a, k)
        res = []
        for n in keys:
            l = g[n]
            c = counts(l)
            v = Counter((r['Actor'] for r in l if single(r)))
            res.append({k: n, **({'Label': l[0]['Label'], 'Category': l[0]['Category']} if k == 'Pattern' else {}), **c, 'Total': len(l), 'Single': sum(v.values()), 'Distinct_single_roles': len(v), 'Dominant_share_single': round(max(v.values()) / sum(v.values()), 5) if v else '', 'Entropy_bits': round(entropy(v), 5) if v else ''})
        return res
    pats = summary('Pattern', sorted(groups(a, 'Pattern'), key=lambda t: (cats.index(t[:2]), t)))
    levels = summary('Level', ['Micro', 'Meso', 'Macro'])
    cat = summary('Category', cats)
    acts = [dict(Role=k, Before=sum((r['Actor'] == k for r in previous)), Final=counts(a)[k], Share_pct=round(counts(a)[k] * 100 / 232, 2), Episodes=len(set((r['Episode'] for r in a if r['Actor'] == k)))) for k in roles]
    for name, rows in [('Patterns_40', pats), ('Levels', levels), ('Categories', cat), ('Actor_summary', acts)]:
        save(T / (name + '.csv'), rows)
    save(D / 'SCEN_Episodes_118_Final.csv', [{**r, **counts(groups(a, 'Episode')[r['Source']])} for r in mat])
    S = [div(a, i) for i in range(2, 6)] + [div([r for r in a if r['Parent_evidence'] == 'Direct']), div(J), div([r for r in a if r['Actor'] in roles[:2]]), div(a, comb=True), div(J, 4, 2), div([r for r in a if not (r['Actor'] == 'Venture' and r['Category'] == 'MI')])]
    s3 = [dict(Rule=k, Eligible=d, Diverse=n, Percent=round(n * 100 / d, 1)) for (n, d), k in zip(S, ['Min 2', 'Min 3', 'Min 4', 'Min 5', 'Direct', 'Single', 'Founder and venture only', 'Founder and venture pooled', 'Two per role', 'Exclude seven MI'])]
    save(T / 'S3_sensitivity.csv', s3)
    loo = [dict(Episode=e, All='%d/%d' % div([r for r in a if r['Episode'] != e]), Single='%d/%d' % div([r for r in J if r['Episode'] != e])) for e in eps]
    save(T / 'Deletion_83.csv', loo)
    m5 = []
    for label, ll, f in [('Interview', J, 'Episode'), ('Guest', J, 'Guest'), ('Exclude MI7', [r for r in J if not (r['Category'] == 'MI' and r['Actor'] == 'Venture')], 'Episode'), ('Direct', [r for r in J if r['Parent_evidence'] == 'Direct'], 'Episode'), ('Pooled', [dict(r, Actor='Venture' if r['Actor'] == 'Entrepreneur' else r['Actor']) for r in J], 'Episode')]:
        pred = predict(ll, f)
        if label == 'Interview':
            out = pred
        m5.append(dict(Specification=label, N=len(ll), **{k: sum((z[2] for z in pred if z[1] == j)) for j, k in enumerate(['Overall', 'Level', 'Category', 'Pattern'])}))
    save(T / 'S5_matching.csv', m5)
    save(T / 'Held_out_predictions.csv', [dict(zip(['Episode', 'Rule', 'Match', 'Unseen', 'ID', 'Prediction', 'Recorded'], (z[0], ['Overall', 'Level', 'Category', 'Pattern'][z[1]], *z[2:]))) for z in out])
    E = sorted(set((z[0] for z in out)))
    V = [[sum((z[2] for z in out if z[0] == e and z[1] == j)) for j in range(4)] + [len(groups(J, 'Episode')[e])] for e in E]
    rng = random.Random(20261226)
    diff = []
    for _ in range(10000):
        s = list(map(sum, zip(*rng.choices(V, k=len(V)))))
        diff.append([(s[j] - s[j - 1]) / s[-1] * 100 for j in range(1, 4)])
    save(T / 'Bootstrap_10000.csv', [dict(Draw=i + 1, Level_gain=d[0], Category_gain=d[1], Pattern_gain=d[2]) for i, d in enumerate(diff)])
    save(T / 'Concentration.csv', [dict(Rule=k, Full=n, Entropy=h, Information_gain_bits=measures(J)[0][1] - h, Held_out=m5[0][k], Percent=100 * m5[0][k] / len(J)) for k, (n, h) in zip(['Overall', 'Level', 'Category', 'Pattern'], measures(J))])
    old = [dict(r, Actor=r['Pre_review_actor'] if r['ID'] in ROLE_EDITS else r['Actor']) for r in a]
    save(T / 'Changes_by_pattern.csv', [dict(Pattern=k, Before=len(set((r['Actor'] for r in old if r['Pattern'] == k and single(r)))), Final=len(set((r['Actor'] for r in a if r['Pattern'] == k and single(r))))) for k in groups(a, 'Pattern')])
    freq = Counter((tuple((k for k in ['Micro', 'Meso', 'Macro'] if any((r['Level'] == k for r in l)))) for l in groups(a, 'Episode').values()))
    over = sorted(freq.items(), key=lambda x: (len(x[0]), -x[1]))
    save(T / 'Overlap.csv', [dict(Levels=' + '.join(k), Episodes=v) for k, v in over])
    fr = [len(groups(groups(a, 'Category')[k], 'Episode')) for k in cats]
    save(T / 'RQ1_coverage.csv', [dict(Category=k, Interviews=v, Percent=round(100 * v / 118, 1)) for k, v in zip(cats, fr)])
    assert sum(freq.values()) == 83 and sum(counts(a).values()) == 232
    extra = []
    for lab, R in [('Before final audit', prior), ('Pre-coverage', frozen), ('Including COV012', previous), ('Final', a), ('Exclude S110', [r for r in a if r['Episode'] != 'S110']), ('Revert S110 only', [dict(r, Actor=r['Pre_review_actor']) if r['Episode'] == 'S110' else r for r in a])]:
        jj = [r for r in R if single(r)]
        pr = predict(jj, 'Episode')
        extra.append(dict(Sample=lab, Total=len(R), Single=len(jj), Diverse=div(R)[0], Eligible=div(R)[1], **{k: sum((z[2] for z in pr if z[1] == j)) for j, k in enumerate(['Overall', 'Level', 'Category', 'Pattern'])}))
    save(T / 'S110_check.csv', extra)
    assert len(J) == 228 and len(pats) == 40 and (sum(fr) == 163)
    assert len(diff) == 10000 and len(out) == 912
    assert len({r['ID'] for r in a}) == 232 and all((r['ID'] != 'SUP018' for r in a))
    assert len(set((r['Episode'] for r in J))) == 83
    assert Counter((int(t[k]) for t in mat for k in cats)) == Counter({0: 663, 1: 3, 2: 160})
    return (a, orig, prior, frozen, pats, acts, roles, measures(J), list(m5[0].values())[2:])


def diagnostics(v):
    """Independently refit each held-out group and compare every prediction."""
    C = Counter

    def save(name, h, rows):
        write_grid(v / 'Tables' / (name + '.csv'), h, rows)
    m = v / 'Data/SCEN_Master_232.csv'

    r = read(m)
    e = {a['Source']: a for a in read(v / 'Data/SCEN_Episodes_118_Final.csv')}
    assert len(e) == 118 and len(r) == len(set((a['ID'] for a in r))) == 232
    rr = [a for a in r if a['Actor'] != 'Multiple actors']
    roles = list(dict(C((x['Actor'] for x in rr)).most_common()))
    rules = ['Overall', 'Level', 'Category', 'Pattern']
    old = {(a['ID'], a['Rule']): a['Prediction'] for a in read(v / 'Tables/Held_out_predictions.csv')}
    training = []
    metrics = []
    result = []
    detail = []
    ties = []

    def pct(a):
        return round(100 * a, 1)
    for s, R in [('All', rr), ('Prior 218', [a for a in rr if not a['ID'].startswith('COV')]), ('Original survivors', [a for a in rr if a['ID'].startswith('IF')]), ('Without SUP', [a for a in rr if not a['ID'].startswith('SUP')]), ('Refit without micro', [a for a in rr if a['Level'] != 'Micro'])]:
        for j, k in enumerate(rules):
            rows = []
            for a in R:
                tr = [x for x in R if x['Episode'] != a['Episode']]
                freq = [C((x['Actor'] for x in tr if x[b] == a[b])) for b in rules[1:j + 1][::-1]] + [C((x['Actor'] for x in tr))]
                f = freq[0]
                lab = 'Unseen' if not f else 'Tie' if list(f.values()).count(max(f.values())) > 1 else 'Unique'
                pred = min(freq[-1], key=lambda u: tuple((-c[u] for c in freq)) + (u,))
                if s == 'All':
                    assert pred == old[a['ID'], k]
                    if a['Actor'] == roles[3]:
                        n = f[roles[3]]
                        training.append([a['ID'], k, n, max(f.values(), default=0), 'Absent' if not n else 'Minority' if n < max(f.values()) else 'Tied' if lab == 'Tie' else 'Leader', pred])
                rows.append((a['Episode'], a['Actor'], pred == a['Actor'], lab))
                detail.append([s, k, a['ID'], a['Episode'], a['Actor'], pred, lab, int(pred == a['Actor'])])

            def stat(z):
                return [len(z), sum((x[2] for x in z)), pct(st.mean((x[2] for x in z)))]
            vals = []
            for role in roles:
                g = [x for x in rows if x[1] == role]
                if g:
                    vals.append(st.mean((x[2] for x in g)))
                    if s == 'All':
                        result.append([k, role, *stat(g)])
            eps = set((x[0] for x in rows))
            metrics.append([s, k, len(eps), *stat(rows), pct(st.mean((st.mean((x[2] for x in rows if x[0] == t)) for t in eps))), pct(st.mean(vals))])
            if s == 'All':
                for l in ['Unique', 'Tie', 'Unseen']:
                    z = [x for x in rows if x[3] == l]
                    if z:
                        ties.append([k, l, *stat(z)])
    save('Predictions', ['Sample', 'Rule', 'ID', 'Episode', 'Recorded', 'Predicted', 'Status', 'Match'], detail)
    save('Recall', ['Rule', 'Actor', 'N', 'Correct', 'Recall'], result)
    save('Metrics', ['Sample', 'Rule', 'Episodes', 'N', 'Correct', 'Accuracy', 'Equal_episode', 'Balanced'], metrics)
    save('Fallback', ['Rule', 'Status', 'N', 'Correct', 'Accuracy'], ties)
    P = {(i, k): (b, y, l, h) for s, k, i, t, b, y, l, h in detail if s == 'All'}
    z = []
    for l in ['Unique', 'Tie', 'Unseen']:
        ids = [i for i, k in P if k == 'Pattern' and P[i, k][2] == l]
        z.append([l, len(ids)] + [sum((P[i, k][3] for i in ids)) for k in rules[2:]])
    save('Paired_diagnostics', ['Status', 'N', 'Category', 'Pattern'], z)
    save('Customer_training',['ID','Rule','Customer_n','Max_n','Status','Prediction'],training)


terms = dict(MI='know how|skills?|knowledge|expertise|test|testing|understand', MC='family|children|kids|guilt|parenting|childcare', HC='capital|cash|money|funding|financ\\w*|hire|hiring|talent|staff|loan|credit|investors?', SC='trust|network|connections?|credibility|contacts?|introductions?', NO='discrimination|bias|stereotypes?|racism|sexism|gender|prejudice', FI='regulat\\w*|laws?|legal|licen[cs]\\w*|permits?|compliance|visas?|rules?|polic(?:y|ies)', MD='monopol\\w*|only (?:one )?(?:buyer|purchaser)|price fixing|market power')
cue = re.compile("\\b(?:can['’]t|cannot|couldn['’]t|unable|lack(?:ed|ing)?|barriers?|struggl\\w*|difficult\\w*|hard(?:er)?|not enough|shortage|denied|refused|prevent\\w*|blocked)\\b", re.I)


def main_figures(root):
    F, T, P = (root / 'Figures', root / 'Tables', root / 'Preview')
    v = root
    rd = read
    c = H = path = None
    navy = '#153349'
    teal = '#006D68'
    light = '#E6F2F0'
    gray = '#425C6B'
    pale = '#F2F6F8'
    line = '#CCDADF'
    gold = '#984913'
    white = '#FFFFFF'

    def start(i, h):
        nonlocal c, H, path
        H = h
        path = F / f'Figure_{i}.pdf'
        c = Canvas(str(path), pagesize=(560, h))
        c.setTitle('SCEN | Figure ' + str(i))

    def tx(x, y, s, z=11, col=navy, b=False, a='l', lim=560):
        s = str(s)
        font = 'Helvetica-Bold' if b else 'Helvetica'
        c.setFont(font, min(z, z * lim / max(1, c.stringWidth(s, font, z))))
        c.setFillColor(HexColor(col))
        {'l': c.drawString, 'r': c.drawRightString, 'c': c.drawCentredString}[a](x, H - y, s)

    def rect(x, y, w, h, color):
        c.setFillColor(HexColor(color))
        c.rect(x, H - y - h, w, h, stroke=0, fill=1)

    def dot(x, y, r, color):
        c.setFillColor(HexColor(color))
        c.circle(x, H - y, r, stroke=0, fill=1)

    def seg(x, y, x2, y2, color=line, w=1):
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(w)
        c.line(x, H - y, x2, H - y2)

    def end():
        c.showPage()
        c.save()
        with pdf.PdfDocument(path) as d:
            d[0].render(scale=600 / 72).to_pil().save(path.with_suffix('.png'), dpi=(600, 600))
            d[0].render(scale=2).to_pil().save(P / (path.stem + '.png'))
    start(1, 260)
    rect(1, 2, 558, 55, navy)
    tx(280, 24, 'Restricted activity', 16, white, 1, 'c')
    tx(280, 43, 'What became harder, slower, less affordable or unavailable?', 12, white, 0, 'c')
    for x in [140, 420]:
        seg(x, 57, x, 75, gray, 1.5)
        seg(x, 198, x, 216, gray, 1.5)
    for j, (h, q, steps) in enumerate([('Constraint locus', 'Which condition limits the activity?', ['Theoretical level', 'Constraint category', 'Empirical pattern']), ('Actor incidence', 'Whose options are restricted?', ['Identify the party performing the action.', 'Distinguish that party from the speaker', 'and from whoever sets the condition.'])]):
        x = 1 + 282 * j
        rect(x, 75, 276, 123, light if not j else pale)
        rect(x, 75, 276, 3, teal if not j else navy)
        tx(x + 138, 100, h, 15, teal if not j else navy, 1, 'c')
        tx(x + 138, 119, q, 11.7, navy, 1, 'c')
        seg(x + 15, 130, x + 261, 130)
        for i, s in enumerate(steps):
            tx(x + 138, 149 + i * 17, s, 11.5, gray, 0, 'c')
    rect(1, 216, 558, 41, navy)
    tx(280, 241, 'Which condition restricted which activity for whom?', 14, white, 1, 'c')
    end()
    names = dict(zip('HC FI SC MI NO MC MD'.split(), ['Human and financial capital', 'Formal institutions', 'Social capital', 'Intellectual', 'Informal norms', 'Cultural', 'Market distortions']))
    start(2, 272)
    tx(4, 16, 'Constraint', 11, gray, 1)
    tx(298, 16, 'Share of 118 episodes', 11, gray, 1, 'c')
    tx(437, 16, 'n', 11, gray, 1, 'r')
    tx(555, 16, '%   [95% interval]', 11, gray, 1, 'r')
    for j in range(6):
        x = 185 + j * 45
        seg(x, 27, x, 234)
        tx(x, 251, str(j * 10) + '%', 10, gray, 0, 'c')
    for i, r in enumerate(rd(root / 'Tables/Intervals.csv')):
        y = 41 + 30 * i
        tx(4, y + 4, names[r['Category']], 11, navy, 1, 'l', 173)
        val, l, u = [float(r[k]) for k in ['Percent', 'Low', 'High']]
        xl = 185 + 4.5 * l
        xu = 185 + 4.5 * u
        seg(xl, y, xu, y, teal, 2)
        for x in [xl, xu]:
            seg(x, y - 4, x, y + 4, teal, 1.5)
        dot(185 + 4.5 * val, y, 5, navy)
        tx(437, y + 4, r['Count'], 11, navy, 1, 'r')
        tx(555, y + 4, f'{val:.1f}   [{l:.1f}, {u:.1f}]', 11, navy, 0, 'r')
    end()
    start(3, 291)
    tx(5, 16, 'Episodes at each level', 11, gray, 1)
    tx(374, 16, 'Episodes in each exact combination', 11, gray, 1, 'c')
    groups = [(key, sum((int(r['Episodes']) for r in rd(T / 'Overlap.csv') if key in r['Levels']))) for key in ['Micro', 'Meso', 'Macro']]
    for i, (k, n) in enumerate(groups):
        y = 186 + i * 33
        rect(1, y - 14, 558, 28, pale if i % 2 == 0 else white)
        rect(114 - 1.8 * n, y - 6, n * 1.8, 12, gray)
        tx(124, y + 4, n, 11, navy, 1)
        tx(197, y + 4, k, 11, navy, 1, 'r')
    for i, r in enumerate(sorted(rd(v / 'Tables/Overlap.csv'), key=lambda x: -int(x['Episodes']))):
        x = 233 + i * 50
        lev = r['Levels'].split(' + ')
        n = int(r['Episodes'])
        co = teal if len(lev) > 1 else navy
        rect(x - 16, 158 - 6 * n, 32, 6 * n, co)
        tx(x, 151 - 6 * n, n, 12, co, 1, 'c')
        ys = [186 + j * 33 for j, (k, _) in enumerate(groups) if k in lev]
        seg(x, min(ys), x, max(ys), co, 2)
        for j in range(3):
            y = 186 + j * 33
            dot(x, y, 6 if y in ys else 3, co if y in ys else line)
    seg(211, 158, 555, 158, gray)
    tx(4, 285, 'Each of the 83 episodes appears in one column. Connected dots indicate levels reported together.', 11, gray)
    end()
    start(4, 333)
    roles = ['Venture', 'Entrepreneur', 'Community or ecosystem', 'Customer or service user', 'Household', 'Multiple actors']
    for i, k in enumerate(['Category', 'Venture', 'Founder', 'Community', 'Customer', 'Household', 'Multiple', 'Total']):
        tx([4, 181, 240, 300, 362, 421, 480, 539][i], 16, k, 10.5, gray, 1, 'c' if i else 'l', 59 if i else 130)
    for i, r in enumerate(rd(v / 'Tables/Categories.csv')):
        y = 27 + i * 42
        n = int(r['Total'])
        tx(4, y + 23, names[r['Category']], 10.6, navy, 1, 'l', 143)
        for j, k in enumerate(roles):
            a = int(r[k])
            u = a / n
            x = [181, 240, 300, 362, 421, 480][j]
            col = navy if u >= 0.6 else teal if u >= 0.35 else '#A4D5CF' if u >= 0.15 else light if u else pale
            rect(x - 28.5, y, 57, 39, col)
            fg = white if u >= 0.35 else navy
            tx(x, y + 16, a, 12, fg, 1, 'c')
            if a:
                tx(x, y + 31, f'{u:.1%}', 10, fg, 0, 'c')
        tx(539, y + 23, n, 12, navy, 1, 'c')
        if i in [1, 3]:
            seg(4, y + 40.5, 554, y + 40.5, gray, 0.7)
    end()
    start(5, 652)
    tx(3, 16, 'Empirical pattern', 11, gray, 1)
    for j, s in enumerate(['Venture', 'Founder', 'Group', 'Client', 'Home', 'Roles', 'n']):
        tx(310 + 39 * j, 16, s, 9.8, gray, 1, 'c', 37)
    rows = sorted([r for r in rd(v / 'Tables/Patterns_40.csv') if int(r['Total']) >= 2], key=lambda r: (-int(r['Distinct_single_roles']), -int(r['Total']), r['Pattern']))
    assert len(rows) == 29
    for i, r in enumerate(rows):
        y = 36 + i * 20.25
        d = int(r['Distinct_single_roles'])
        if i % 2 == 0:
            rect(0, y - 9.5, 558, 19, pale)
        if i and rows[i - 1]['Distinct_single_roles'] != str(d):
            seg(2, y - 10, 558, y - 10, gray, 0.85)
        tx(3, y + 3.6, r['Pattern'], 10, teal, 1)
        tx(34, y + 3.6, r['Label'], 10.8, navy, 0, 'l', 250)
        for j, k in enumerate(roles[:5]):
            x = 310 + j * 39
            z = int(r[k])
            if z:
                dot(x, y, 8.7, teal if d > 1 else gray)
                tx(x, y + 3.4, z, 9.9, white, 1, 'c')
            else:
                dot(x, y, 1.7, line)
        tx(505, y + 3.6, d, 11, navy, 1, 'c')
        tx(544, y + 3.6, r['Total'], 10.5, gray, 0, 'c')
    tx(3, 629, 'Numbers in circles count single-role assignments. The total n also includes shared assignments.', 10.7, gray)
    tx(3, 645, 'Group = community or ecosystem. Client = customer or service user. Home = household.', 10.7, gray)
    end()


def supplement_figures(root,pats,acts,roles,full,held):
    F, T, P = (root / 'Figures', root / 'Tables', root / 'Preview')
    v = root
    rd = read
    c = H = path = None
    navy = '#193950'
    teal = '#00766E'
    gray = '#466175'
    pale = '#E8F1F3'
    gold = '#A14D21'
    white = '#FFFFFF'

    def start(file, h):
        nonlocal c, H, path
        path = F / ('Figure_' + file + '.pdf')
        H = h
        c = Canvas(str(path), pagesize=(510, H))
        c.setTitle('SCEN | Figure ' + file)

    def tx(x, y, s, size=10, col=navy, b=False, align='l', limit=510):
        s = str(s)
        font = 'Helvetica-Bold' if b else 'Helvetica'
        size = min(size, size * limit / max(c.stringWidth(s, font, size), 0.1))
        c.setFont(font, size)
        c.setFillColor(HexColor(col))
        {'l': c.drawString, 'r': c.drawRightString, 'c': c.drawCentredString}[align](x, H - y, s)

    def box(x, y, w, h, col):
        c.setFillColor(HexColor(col))
        c.rect(x, H - y - h, w, h, fill=1, stroke=0)

    def end():
        c.showPage()
        c.save()
        with pdf.PdfDocument(path) as doc:
            doc[0].render(scale=600 / 72).to_pil().save(path.with_suffix('.png'), dpi=(600, 600))
    start('S3', 205)
    tx(5, 12, 'Information used', 10, gray, 1)
    tx(423, 12, 'Full sample', 9, gray, 1, 'r')
    tx(505, 12, 'Held out', 9, teal, 1, 'r')
    for i in range(5):
        x = 130 + 58 * i
        box(x, 25, 1, 145, pale)
        tx(x, 188, str(20 * i) + '%', 9, gray, 0, 'c')
    for j, (label, (v, h), m) in enumerate(zip(['Overall majority', 'Theoretical level', 'Constraint category', 'Empirical pattern'], full, held)):
        y = 37 + 36 * j
        tx(5, y + 5, label, 10.5)
        box(130, y - 7, v / 228 * 100 * 2.9, 6, gray)
        box(130, y + 1, m / 228 * 100 * 2.9, 6, teal)
        tx(423, y + 5, f'{v / 228:.1%}', 10, gray, 0, 'r')
        tx(505, y + 5, f'{m / 228:.1%}', 11, teal, 1, 'r')
    end()
    start('S2', 694)
    for j, s in enumerate(['V', 'E', 'G', 'C', 'H', 'M', 'U', 'N', 'R']):
        tx(266 + j * 28 + 13, 13, s, 10, navy, 1, 'c')
    tx(2, 13, 'Code     Empirical pattern', 10, navy, 1)
    for j, r in enumerate(pats):
        y = 21 + j * 16.7
        box(0, y, 264, 16, '#EEF3F6' if j % 2 == 0 else white)
        tx(3, y + 11.5, r['Pattern'], 9, teal, 1)
        tx(38, y + 11.5, r['Label'], 9.5, navy, 0, 'l', 224)
        for q, k in enumerate(roles[:5] + roles[6:] + ['Total', 'Distinct_single_roles']):
            n = r[k]
            x = 266 + 28 * q
            co = navy if q == 7 else gold if q == 8 and n > 1 else teal if q < 7 and n >= 5 else '#CCEBE5' if q < 7 and n else pale
            box(x, y, 27, 16, co)
            tx(x + 13, y + 11.5, n if n else '·', 9.5, white if co in [navy, gold, teal] else gray, 1, 'c')
    end()
    start('S1', 209)
    tx(5, 14, 'Attribution', 10, gray, 1)
    tx(392, 14, 'Assignments', 10, navy, 1, 'r')
    tx(505, 14, 'Interviews', 10, teal, 1, 'r')
    for j, r in enumerate(acts):
        y = 25 + 23 * j
        tx(4, y + 11, r['Role'], 10)
        box(145, y, r['Final'] * 1.73, 6, navy)
        box(145, y + 7, r['Episodes'] * 1.73, 6, teal)
        tx(392, y + 11, r['Final'], 10, navy, 1, 'r')
        tx(505, y + 11, r['Episodes'], 10, teal, 1, 'r')
    end()
    rows = read(T / 'Recall.csv')
    start('S4', 233)
    tx(5, 15, 'Share of recorded roles recovered in held-out interviews (%)', 12, navy, 1)
    for j, s in enumerate(['Overall', 'Level', 'Category', 'Pattern']):
        x = 135 + j * 94
        tx(x + 41, 41, s, 11, navy, 1, 'c')
        for i, label in enumerate(['Venture (107)', 'Entrepreneur (58)', 'Community (35)', 'Customer (22)', 'Household (6)']):
            y = 51 + i * 30
            if j == 0:
                tx(5, y + 12, label, 11, navy, 1)
            a = float(rows[j * 5 + i]['Recall'])
            box(x, y + 16, 82, 5, pale)
            if a:
                box(x, y + 16, 0.82 * a, 5, teal)
            tx(x, y + 11, f'{a:.1f}', 10, navy, 1)
    tx(5, 223, 'Each bar runs from 0 to 100%. Parentheses give the number of single-role assignments.', 10, gray)
    end()


def coverage(root, a, orig, frozen, transcripts):
    """Recompute all 826 comparisons. Optionally rebuild the lexical windows."""
    windows = {e:w for e,_,_,_,_,w in EPISODES}
    if transcripts:
        lookup = {digest:e for e,_,_,_,digest,_ in EPISODES}
        seen = set()
        for path in transcripts.iterdir():
            ext = path.suffix.lower()
            if path.name.startswith(('.', '~')) or ext not in ('.docx','.txt') or not path.is_file():
                continue
            body = (' '.join(p.text for p in docx.Document(path).paragraphs)
                    if ext == '.docx' else path.read_text(encoding='utf-8-sig'))
            body = ' '.join(body.split())
            episode = lookup.get(hashlib.sha256(body.encode()).hexdigest())
            if not episode:
                continue
            spans = [body[max(0,x.start()-100):x.end()+100] for x in cue.finditer(body)]
            found = {k:sum(bool(re.search(r'\b(?:'+term+r')\b',w,re.I)) for w in spans)
                     for k,term in terms.items()}
            if {k:n for k,n in found.items() if n} != windows[episode]:
                raise ValueError('Window counts changed in '+episode)
            windows[episode] = found
            seen.add(episode)
        missing = sorted(set(windows)-seen)
        if missing:
            raise ValueError('Unmatched source IDs: '+', '.join(missing))
    T = root/'Tables'
    initial = {r['Episode'] for r in orig}
    before = {(r['Episode'],r['Category']) for r in frozen}
    active = {e for e,k in before}
    matrix = read(root/'Data/SCEN_Episodes_118_Final.csv')
    rows,screen = [],[]
    for r in matrix:
        e = r['Source']
        for k in terms:
            n = windows[e].get(k,0)
            rows.append([e,k,n,r[k],int(any(int(r[j]) for j in terms))])
            if n and (e,k) not in before:
                ids = ','.join(x['ID'] for x in a if x['Episode']==e and x['Category']==k)
                screen.append([e,k,n,int(e not in initial),int(e in active),ids,
                               'Added' if ids else 'No addition'])
    assert len(screen)==100 and sum(r[2] for r in rows)==323
    write_grid(T/'Coverage.csv',['Episode','Category','Windows','Evidence','Any_retained'],rows)
    write_grid(T/'Coverage_100.csv',['Episode','Category','Windows','Previous56','Previous_positive','IDs','Outcome'],screen)
    write_grid(T/'Fingerprint.csv',['Episode','Normalized_SHA256','Characters','Tokens'],
               [[e,h,c,n] for e,_,n,c,h,_ in EPISODES])


def article_tables(root,a,orig,first,second):
    """Construct the publication tables from results and descriptive records."""
    def data(name):
        return read(root/'Tables'/(name+'.csv'))
    tables = {int(i):grid[1:] for i,grid in DESCRIPTIVE.items()}
    def flow(rows):
        evidence={(e,k[:2]):v for e,k,v in rows}
        return [len(EPISODES),len({r[0] for r in rows}),len(evidence),
                list(evidence.values()).count('D'),list(evidence.values()).count('I'),
                len(rows),len({r[1] for r in rows})]
    def extract(sample):
        return flow([(r['Episode'],r['Pattern'],r['Parent_evidence'][0]) for r in sample])
    labels=['Interviews in corpus','Interviews with identified constraints','Episode–category pairs',
            'Direct evidence','Indirect evidence','Episode–pattern assignments','Distinct empirical patterns']
    tables[2]=list(zip(labels,flow([(e,k,v) for _,e,k,v,_ in PROPOSALS]),extract(orig),extract(a)))
    keys=list(ACTORS.values())[:5]+['Multiple actors','Total']
    tables[3]=[[r['Level']]+[int(r[k]) for k in keys] for r in data('Levels')]
    tables[3].append(['Total']+[sum(col) for col in list(zip(*tables[3]))[1:]])
    rules=['Overall','Level','Category','Pattern']
    titles=['Overall majority','Three levels','Seven categories','Forty patterns']
    tables[5]=[[l,r['Full'],r['Held_out'],f"{float(r['Percent']):.1f}%"] for l,r in zip(titles,data('Concentration'))]
    tables[6]=[]
    for role in ['Venture','Entrepreneur','Community','Customer','Household']:
        z=[r for r in data('Recall') if r['Actor'].startswith(role)]
        tables[6].append([role,z[0]['N']]+[f"{r['Correct']} ({float(r['Recall']):.1f})" for r in z])
    metrics=data('Metrics')
    for label,n,k in [('Accuracy',metrics[0]['N'],'Accuracy'),('Balanced accuracy','5 roles','Balanced')]:
        tables[6].append([label,n]+[r[k]+'%' for r in metrics[:4]])
    for idx,(aa,ad,da,dd) in [(7,first),(14,second)]:
        grid=[['Approve',aa,ad],['Disapprove',da,dd]]
        if idx==7:
            for row in grid:
                row.append(0)
            grid.append(['Insufficient',0,0,0])
        for row in grid:
            row.append(sum(row[1:]))
        grid.append(['Total']+[sum(col) for col in list(zip(*grid))[1:]])
        tables[idx]=grid
    labels=['Observed agreement','Cohen’s κ','AC1, three available responses','AC1, two observed responses',
            'Approval-specific agreement','Rejection-specific agreement']
    tables[8]=[[label]+[f'{float(v):.3f}' for v in list(data('Agreement_223')[i].values())[1:]]
               for label,i in zip(labels,[0,3,1,2,4,5])]
    labels=['At least two episodes','At least three episodes','At least four episodes','At least five episodes',
            'Direct parent evidence only','Single-role assignments only','Venture and entrepreneur only',
            'Founder and venture combined','Two episodes per role for at least two roles','Exclude seven intellectual assignments']
    tables[9]=[[label,*list(r.values())[1:]] for label,r in zip(labels,data('S3_sensitivity'))]
    deletions=data('Deletion_83')
    tables[10]=[[x]+[sum(r[k]==x for r in deletions) for k in ['All','Single']]
                for x in ('21/29','21/28','20/28','20/29')]
    tables[10].append(['Total',len(deletions),len(deletions)])
    labels=['Hold out one interview','Hold out one exact guest listing','Exclude seven intellectual cases',
            'Direct parent evidence only','Combine founder and venture']
    tables[13]=[[label,*list(r.values())[1:]] for label,r in zip(labels,data('S5_matching'))]
    tables[15]=[[r['Metric']]+[f'{float(v):.3f}' for v in list(r.values())[1:4]]+
                [format(int(r['Valid_resamples']),',')] for r in data('Agreement')]
    def shares(counts):
        return [[k,n,f'{100*n/sum(counts.values()):.1f}'] for k,n in counts.items()]
    tables[17]=shares(GENDER)+[['Industry (118 episodes)','n','%']]+shares({k: INDUSTRY[k] for k in ['Technology, software and digital platforms', 'Business support, consulting and economic development', 'Education, training and career services', 'Fashion, consumer goods and retail', 'Health and life sciences', 'Finance, banking and investment', 'Marketing, media and creative services', 'Engineering, energy and industrial systems', 'Tourism, sports and recreation', 'Housing, real estate and leasing', 'Food and beverage', 'Mixed sectors']})
    predictions=[r for r in data('Predictions') if r['Sample']=='All']
    tables[19]=[]
    for label,prefix in [('Full sample',''),('Original survivors, fixed','IF'),('Supplement, fixed','SUP'),('Coverage, fixed','COV')]:
        rows=[r for r in predictions if r['ID'].startswith(prefix)]
        tables[19].append([label,len(rows)//4]+[sum(int(x['Match']) for x in rows if x['Rule']==k) for k in rules])
    for label,key in [('Without coverage, refit','Prior 218'),('Without supplement, refit','Without SUP'),('Without both, refit','Original survivors')]:
        rows=[r for r in metrics if r['Sample']==key]
        tables[19].append([label,rows[0]['N']]+[r['Correct'] for r in rows])
    tables[20]=[[r['Category'],r['Single'],r['Distinct_single_roles'],*CUES[r['Category']]] for r in data('Categories')]
    tables[21]=[]
    for label,key in [('Full','All'),('Prior 218','Prior 218'),('Without micro','Refit without micro')]:
        for weighting,k in [('Assignment','Accuracy'),('Interview','Equal_episode'),('Role','Balanced')]:
            tables[21].append([label,weighting]+[r[k] for r in metrics if r['Sample']==key])
    tables[22]=[[l,int(r['N']),int(r['Category']),int(r['Pattern']),int(r['Category'])-int(r['Pattern'])]
                for l,r in zip(['Unique leader','Tied leaders','Unseen'],data('Paired_diagnostics'))]
    tables[22].append(['Total']+[sum(col) for col in list(zip(*tables[22]))[1:]])
    names=['Human and financial capital','Formal institutions','Social capital','Intellectual','Informal norms','Cultural','Market distortions']
    tables[24]=[[k,r['Count'],f"{float(r['Percent']):.1f}",f"{float(r['Low']):.1f} to {float(r['High']):.1f}",
                 f"{float(r['Guest_low']):.1f} to {float(r['Guest_high']):.1f}"] for k,r in zip(names,data('Intervals'))]
    def pvalue(x):
        return '<.001' if float(x)<.001 else format(float(x),'.4f').lstrip('0')
    tables[25]=[[r['A']+' vs '+r['B'],r['A_only'],r['B_only'],format(float(r['Diff_pp']),'.1f'),
                 pvalue(r['Raw']),pvalue(r['Holm']),format(int(r['Selections_significant']),',')] for r in data('McNemar_Holm')]
    for i,caption in enumerate(CAPTIONS):
        write_grid(root/'Article'/(caption.split('.')[0].replace(' ','_')+'.csv'),HEADINGS[i],tables[i])
    return tables


def export_word(root,tables,extra=False):
    """Create separate editable results books for the main text and supplement."""
    from docx.shared import Inches, Pt, RGBColor
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    d = docx.Document()
    sec=d.sections[0]
    sec.page_width,sec.page_height=Inches(8.5),Inches(11)
    sec.left_margin=sec.right_margin=Inches(.65)
    sec.top_margin=sec.bottom_margin=Inches(.75)
    label='Supplement' if extra else 'Main'
    sec.header.paragraphs[0].text='SCEN    /    v18     •     '+label+' tables and figures'
    d.core_properties.title=TITLE+' | '+label+' exhibits'
    d.core_properties.author='SCEN replication'
    normal=d.styles['Normal']
    normal.font.name='Calibri'
    normal.font.size=Pt(10)
    normal.paragraph_format.space_after=Pt(3)
    normal.paragraph_format.line_spacing=1.05
    for i in (range(7,26) if extra else range(7)):
        if i not in (0,7):
            d.add_page_break()
        else:
            d.add_heading(TITLE,0)
        d.add_heading(CAPTIONS[i],2)
        grid=[HEADINGS[i],*tables[i]]
        widths={0:[2,3,4],1:[1,2.5,5],2:[3,1,1,1],4:[1.3,1.4,5],8:[4,1,1,1],
                9:[4,1.2,1.5,1],11:[2,3,3],12:[1,6],13:[3,1.3,1,1,1,1],
                15:[2.5,1,1,1,1.2],16:[1.5,1,1.2,4],17:[5,1,1],18:[1.5,1.4,5],
                19:[3,1,1,1,1,1],20:[1,.7,.9,2.7,4],23:[1.5,.8,1.5,4]}.get(i,[1]*len(grid[0]))
        t=d.add_table(rows=0,cols=len(widths))
        t.autofit=False
        for col,w in zip(t.columns,widths):
            col.width=Inches(7.2*w/sum(widths))
        for j,values in enumerate(grid):
            assert len(values)==len(widths)
            row=t.add_row()
            if not j:
                row._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
            for k,(cell,value) in enumerate(zip(row.cells,values)):
                shade=OxmlElement('w:shd')
                shade.set(qn('w:fill'),'18364B' if not j else ('E8F3F1' if j%2 else 'F6F9FB'))
                cell._tc.get_or_add_tcPr().append(shade)
                para=cell.paragraphs[0]
                para.paragraph_format.space_before=Pt(4)
                run=para.add_run(str(value))
                run.font.size=Pt(9 if len(widths)>5 or len(grid)>11 else 10)
                run.bold=not j or k==0
                run.font.color.rgb=RGBColor.from_string('FFFFFF' if not j else '17364A')
        if i==23:
            d.add_paragraph('P counts original Word paragraphs including blanks. L counts plain-text lines. The initial review used nonempty paragraphs.')
    for i in (range(5,9) if extra else range(5)):
        d.add_page_break()
        caption=FIGURE_CAPTIONS[i]
        d.add_heading(caption,2)
        file=root/'Figures'/(caption.split('.')[0].replace(' ','_')+'.png')
        d.add_picture(str(file),width=Inches(6 if i in (4,6) else 7))
    path=root/('SCEN_'+label+'_Exhibits.docx')
    d.save(path)
    check=docx.Document(path)
    assert len(check.tables)==(19 if extra else 7) and len(check.inline_shapes)==(4 if extra else 5)


def verify(root,tables,raw):
    """Fail visibly on changes to study totals or statistical checkpoints."""
    T=root/'Tables'
    def result(name):
        return read(T/(name+'.csv'))
    q=float(result('Cochran_Q')[0]['Q'])
    checks=[
        (len(tables)==26 and len(list((root/'Article').glob('*.csv')))==26,'26 article tables'),
        (len(list((root/'Figures').glob('*.png')))==9 and len(list((root/'Figures').glob('*.pdf')))==9,'9 figures in PDF and PNG'),
        (sum(r[2] for r in EPISODES)==653918,'653,918 whitespace tokens'),
        (len(result('Bootstrap_10000'))==10000,'10,000 bootstrap draws'),
        (len(result('Held_out_predictions'))==912,'228 single-role observations x 4 rules'),
        ([int(r['Held_out']) for r in result('Concentration')]==[107,130,134,128],'Overall, level, category and pattern matches'),
        (sum(float(r['Holm'])<=.05 for r in result('McNemar_Holm'))==8,'8 significant Holm comparisons'),
        (math.isclose(q,70.27624309392266),'Cochran Q'),
        (tables[9][0][1:]==['29','21','72.4'],'21 of 29 recurring patterns span roles'),
        (tables[2][5][-1]==232,'232 final assignments'),
        (len(result('Agreement'))==9 and len(result('Agreement_223'))==6,'Both review rounds'),
        (sum(int(x['Total']) for x in result('Patterns_40') if x['Pattern']=='SC3')==15,'15 trust and credibility assignments'),
        (next(x['Count'] for x in result('Intervals') if x['Category']=='NO')=='16','16 interviews reporting informal norms')
    ]
    if any(not passed for passed,_ in checks):
        raise RuntimeError([label for passed,label in checks if not passed])
    source='Verified 118 supplied texts and recomputed the lexical screen.' if raw else 'Used archived lexical window counts. No transcripts read.'
    lines=[TITLE,source,'']+['PASS  '+label for _,label in checks]
    (root/'Checks.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description='Reproduce the SCEN v18 analysis from embedded coded observations.')
    parser.add_argument('--out',type=Path,default=Path('SCEN_results'),help='New or empty output folder')
    parser.add_argument('--transcripts',type=Path,help='Optional original DOCX/TXT folder for the lexical audit')
    args=parser.parse_args()
    if not __debug__:
        parser.error('Use normal Python mode so validation checks are enabled.')
    dest=args.out.resolve()
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        if args.out!=Path('SCEN_results'):
            parser.error('Output folder is occupied. Choose an empty folder.')
        dest=Path(tempfile.mkdtemp(prefix='SCEN_results_',dir=dest.parent))
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root=Path(tmp)/'results'
        for name in ['Data','Tables','Article','Figures','Preview']:
            (root/name).mkdir(parents=True)
        a,orig,prior,frozen,*figure_data=analyse(root)
        frequency_tests(root,a)
        diagnostics(root)
        coverage(root,a,orig,frozen,args.transcripts)
        first=proposal_agreement(root)
        second=actor_agreement(root)
        tables=article_tables(root,a,orig,first,second)
        main_figures(root)
        supplement_figures(root,*figure_data)
        export_word(root,tables)
        export_word(root,tables,True)
        verify(root,tables,args.transcripts)
        if dest.exists():
            dest.rmdir()
        root.rename(dest)
    print((dest/'Checks.txt').read_text(encoding='utf-8'))
    print('Results written to',dest)


# Embedded research inputs. See the README for field definitions.
TITLE = 'Whose Constraint Is It? Distinguishing Constraint Locus from Actor Incidence in Entrepreneurship'

ACTORS = {
    'V': 'Venture',
    'E': 'Entrepreneur',
    'G': 'Community or ecosystem',
    'C': 'Customer or service user',
    'H': 'Household',
    'P': 'Partner or supplier',
    'M': 'Multiple actors',
    'U': 'Insufficient evidence',
}

CODEBOOK = [
    ['MI1', 'Micro', 'Market and customer understanding', 'The speaker describes a gap in understanding customers, demand or the route to buyers.'],
    ['MI2', 'Micro', 'Insufficient Validation of Product Assumptions', 'Product assumptions were inadequately tested or relevant market feedback was not used to revisit them.'],
    ['MI3', 'Micro', 'Business or specialist knowledge gaps', 'Missing specialist or business knowledge impeded an identifiable entrepreneurial task. Learning or gaining experience alone is insufficient. Establish the link to entry, operation or participation.'],
    ['MI4', 'Micro', 'Cost estimation and financial literacy', 'The speaker misjudged costs or lacked financial understanding. High costs alone are insufficient.'],
    ['MI5', 'Micro', 'Staffing assumptions', 'An assumption about who was needed on the team or when to hire proved mistaken.'],
    ['MI6', 'Micro', 'Unclear role boundaries', 'Unclear boundaries led to accepting excessive or misplaced responsibility.'],
    ['MC1', 'Micro', 'Family career expectations', 'Family expectations shaped which career or venture felt acceptable.'],
    ['MC2', 'Micro', 'Guilt and emotional responsibility', 'Felt obligation, guilt or anticipated emotional pressure toward others constrained the entrepreneur.'],
    ['MC3', 'Micro', 'Work and family role conflict', 'Work demands conflicted with family time or care, including in the transition to entrepreneurship.'],
    ['MC4', 'Micro', 'Household income obligations', 'Responsibility for household income constrained the ability to pursue or sustain the venture.'],
    ['MC5', 'Micro', 'Cultural identity and occupational fit', 'A mismatch with cultural identity or personal values limited the fit of a career path.'],
    ['HC1', 'Meso', 'Access to investment capital', 'The venture faced difficulty or dependence in securing investment capital.'],
    ['HC2', 'Meso', 'Banking and early credit barriers', 'Bank access, credit history or lending terms restricted funding for the venture or the customers it serves.'],
    ['HC3', 'Meso', 'Cash flow and income pressure', 'Cash or income pressure restricted payment of expenses or continuity. Spending earnings on rent or working unpaid alone does not establish a shortfall.'],
    ['HC4', 'Meso', 'Recruiting and retaining skilled people', 'Obtaining or keeping suitable workers was difficult. International recruitment alone is not conclusive.'],
    ['HC5', 'Meso', 'Affordability of staffing', 'Financial capacity constrained staffing, pay or commitments to employees. Mentioning payroll alone is insufficient.'],
    ['HC6', 'Meso', 'Capacity to finance operations and growth', 'Funding capacity limited operations, inventory, production, development or expansion. A high price or a preference for a cheaper location alone is insufficient. Identify evidence that available financing or affordability restricted a feasible course of action.'],
    ['SC1', 'Meso', 'Access to contacts and intermediaries', 'Access to a key person or organization was limited or depended on an intermediary.'],
    ['SC2', 'Meso', 'Local or sector network gaps', 'Missing relevant local or industry ties restricted a concrete activity. A speculative expansion scenario alone is insufficient.'],
    ['SC3', 'Meso', 'Trust and credibility', 'A credibility deficit or a necessary trust condition restricted a particular transaction, relationship or service. General advice, disrespect alone or trust gained after good service is insufficient.'],
    ['SC4', 'Meso', 'Difficulty reaching a mentor', 'The speaker had difficulty reaching or securing a mentor. Having a mentor alone is insufficient.'],
    ['SC5', 'Meso', 'Partner access, retention or dependency', 'Finding, retaining or depending on a partner or supplier constrained the venture.'],
    ['NO1', 'Macro', 'Gender bias and expectations', 'Gendered expectations or bias shaped treatment or support in the entrepreneurial environment.'],
    ['NO2', 'Macro', 'Age bias', 'Age affected the credibility or treatment the speaker received.'],
    ['NO3', 'Macro', 'Occupational stereotypes', 'A stereotype about a profession affected standing or treatment.'],
    ['NO4', 'Macro', 'Stigma in service use', 'Social stigma limited customers’ willingness to use or discuss the service.'],
    ['NO5', 'Macro', 'Unequal credibility and professional opportunity', 'Unequal recognition or access restricted professional or economic opportunity. Identify the disparity, group or individual and affected opportunity. Do not infer a specific motive without evidence.'],
    ['NO6', 'Macro', 'Social expectations of parents', 'Social or workplace expectations about parenting limited professional participation.'],
    ['NO7', 'Macro', 'Racial Bias and Structural Racism', 'Racial bias or structural racism restricted entrepreneurial or related economic participation. Childhood experience or motivation alone is insufficient. Do not infer racial discrimination solely from a difference in access.'],
    ['FI1', 'Macro', 'Regulatory fit and uncertainty', 'Changing, unclear or ill-fitting rules imposed an interpretation or adaptation burden. Applying a known requirement alone does not establish uncertainty.'],
    ['FI2', 'Macro', 'Licensing, registration and eligibility', 'A licence, registration, eligibility condition or formally required credential governed access. Distinguish a requirement from a preference.'],
    ['FI3', 'Macro', 'Compliance, reporting and standards', 'A compliance, safety, data protection, testing or reporting condition shaped permissible action. Formal procurement or certification requirements may count. Identify the condition and action. Questions or preferences alone do not establish an obligation or a law. Require evidence of an externally imposed obligation. A voluntary internal privacy policy alone is insufficient.'],
    ['FI4', 'Macro', 'Customs and tariffs', 'Customs, duties or tariffs affected cross-border activity.'],
    ['FI5', 'Macro', 'Approval and market entry hurdles', 'Approval procedures, costs or delays made entry or launch harder. Identify the hurdle beyond the existence of a rule.'],
    ['FI6', 'Macro', 'Closures and travel restrictions', 'Externally imposed closures or travel restrictions limited operations.'],
    ['FI7', 'Macro', 'Energy market rules', 'Energy market rules shaped buying or selling power. Technical security standards alone belong under FI3.'],
    ['MD1', 'Macro', 'Buyer concentration', 'A dominant buyer constrained alternative sales channels. This is a study-specific extension.'],
    ['MD2', 'Macro', 'Unequal access to formal markets', 'Structural inequality in access to a formal market restricted participation. A general compliance obligation, lack of equipment or high cost alone does not establish unequal market access.'],
    ['MD3', 'Macro', 'Preferential inventory allocation', 'Preferential allocation limited access to stock. Judge the account as reported.'],
    ['MD4', 'Macro', 'Historical economic exclusion', 'Historical exclusion restricted economic participation. Do not present it as a current restriction.'],
]

PROPOSALS = [
    ['IF001', 'S001', 'MI1', 'D', 'Both approve'],
    ['IF002', 'S005', 'FI1', 'D', 'Both approve'],
    ['IF003', 'S007', 'HC1', 'D', 'Both approve'],
    ['IF004', 'S008', 'SC3', 'D', 'Both approve'],
    ['IF005', 'S009', 'FI2', 'D', 'Keep'],
    ['IF006', 'S009', 'FI4', 'D', 'Both approve'],
    ['IF007', 'S009', 'FI5', 'D', 'Both approve'],
    ['IF008', 'S009', 'HC2', 'D', 'Both approve'],
    ['IF009', 'S010', 'SC1', 'D', 'Both approve'],
    ['IF010', 'S011', 'NO1', 'D', 'Both approve'],
    ['IF011', 'S011', 'NO5', 'D', 'Both approve'],
    ['IF012', 'S011', 'NO7', 'D', 'Both approve'],
    ['IF013', 'S012', 'NO1', 'D', 'Both approve'],
    ['IF014', 'S012', 'NO5', 'D', 'Both approve'],
    ['IF015', 'S012', 'NO6', 'D', 'Both approve'],
    ['IF016', 'S013', 'MI2', 'D', 'Both approve'],
    ['IF017', 'S013', 'MI3', 'D', 'Both approve'],
    ['IF018', 'S013', 'SC2', 'D', 'Both approve'],
    ['IF019', 'S013', 'SC5', 'D', 'Both approve'],
    ['IF020', 'S014', 'HC3', 'D', 'Both approve'],
    ['IF021', 'S014', 'SC5', 'D', 'Remove'],
    ['IF022', 'S016', 'FI1', 'D', 'Both approve'],
    ['IF023', 'S016', 'FI2', 'D', 'Both approve'],
    ['IF024', 'S016', 'FI3', 'D', 'Both approve'],
    ['IF025', 'S016', 'NO4', 'D', 'Both approve'],
    ['IF026', 'S017', 'MI1', 'D', 'Both approve'],
    ['IF027', 'S017', 'SC1', 'D', 'Both approve'],
    ['IF028', 'S018', 'HC1', 'D', 'Both approve'],
    ['IF029', 'S020', 'HC4', 'D', 'Both approve'],
    ['IF030', 'S020', 'NO1', 'I', 'Both approve'],
    ['IF031', 'S020', 'NO5', 'I', 'Both approve'],
    ['IF032', 'S020', 'SC2', 'D', 'Both approve'],
    ['IF033', 'S022', 'MD2', 'I', 'Both approve'],
    ['IF034', 'S022', 'NO1', 'D', 'Both approve'],
    ['IF035', 'S022', 'SC3', 'D', 'Both approve'],
    ['IF036', 'S024', 'MI1', 'I', 'Remove'],
    ['IF037', 'S027', 'SC1', 'D', 'Remove'],
    ['IF038', 'S027', 'SC3', 'D', 'Both approve'],
    ['IF039', 'S028', 'FI2', 'D', 'Both approve'],
    ['IF040', 'S028', 'FI3', 'D', 'Both approve'],
    ['IF041', 'S028', 'FI5', 'D', 'Both approve'],
    ['IF042', 'S028', 'HC1', 'D', 'Both approve'],
    ['IF043', 'S028', 'HC2', 'D', 'Both approve'],
    ['IF044', 'S028', 'HC6', 'D', 'Both approve'],
    ['IF045', 'S028', 'SC1', 'D', 'Merge'],
    ['IF046', 'S029', 'FI1', 'D', 'Both approve'],
    ['IF047', 'S029', 'FI3', 'D', 'Both approve'],
    ['IF048', 'S030', 'FI2', 'D', 'Replace'],
    ['IF049', 'S030', 'MC1', 'D', 'Both approve'],
    ['IF050', 'S030', 'MC2', 'D', 'Both approve'],
    ['IF051', 'S042', 'SC1', 'D', 'Both approve'],
    ['IF052', 'S042', 'SC3', 'D', 'Both approve'],
    ['IF053', 'S043', 'SC1', 'D', 'Replace'],
    ['IF054', 'S043', 'SC3', 'D', 'Both approve'],
    ['IF055', 'S044', 'MC4', 'D', 'Both approve'],
    ['IF056', 'S044', 'NO5', 'D', 'Both approve'],
    ['IF057', 'S044', 'SC2', 'D', 'Both approve'],
    ['IF058', 'S045', 'NO1', 'D', 'Both approve'],
    ['IF059', 'S045', 'NO2', 'D', 'Both approve'],
    ['IF060', 'S045', 'NO5', 'D', 'Both approve'],
    ['IF061', 'S045', 'SC3', 'D', 'Both approve'],
    ['IF062', 'S046', 'FI2', 'D', 'Insufficient evidence'],
    ['IF063', 'S046', 'FI3', 'D', 'Both approve'],
    ['IF064', 'S047', 'HC1', 'D', 'Both approve'],
    ['IF065', 'S047', 'MI3', 'D', 'Both approve'],
    ['IF066', 'S047', 'NO1', 'D', 'Both approve'],
    ['IF067', 'S047', 'NO5', 'D', 'Both approve'],
    ['IF068', 'S047', 'SC1', 'D', 'Both approve'],
    ['IF069', 'S049', 'HC4', 'D', 'Both approve'],
    ['IF070', 'S050', 'HC1', 'D', 'Both approve'],
    ['IF071', 'S050', 'MC3', 'D', 'Both approve'],
    ['IF072', 'S050', 'MC4', 'D', 'Both approve'],
    ['IF073', 'S050', 'SC5', 'D', 'Both approve'],
    ['IF074', 'S051', 'FI2', 'D', 'Both approve'],
    ['IF075', 'S051', 'FI6', 'D', 'Both approve'],
    ['IF076', 'S053', 'FI7', 'D', 'Both approve'],
    ['IF077', 'S053', 'HC5', 'D', 'Both approve'],
    ['IF078', 'S053', 'HC6', 'D', 'Both approve'],
    ['IF079', 'S053', 'MD1', 'D', 'Both approve'],
    ['IF080', 'S053', 'MI4', 'D', 'Merge'],
    ['IF081', 'S053', 'MI5', 'D', 'Both approve'],
    ['IF082', 'S054', 'HC3', 'D', 'Both approve'],
    ['IF083', 'S054', 'MC4', 'D', 'Both approve'],
    ['IF084', 'S059', 'MI3', 'D', 'Both approve'],
    ['IF085', 'S060', 'FI2', 'D', 'Both approve'],
    ['IF086', 'S060', 'HC4', 'D', 'Both approve'],
    ['IF087', 'S060', 'MI1', 'D', 'Both approve'],
    ['IF088', 'S060', 'MI2', 'D', 'Both approve'],
    ['IF089', 'S061', 'HC5', 'D', 'Both approve'],
    ['IF090', 'S061', 'HC6', 'D', 'Both approve'],
    ['IF091', 'S061', 'NO1', 'I', 'Both approve'],
    ['IF092', 'S061', 'NO2', 'I', 'Evidence change'],
    ['IF093', 'S061', 'NO5', 'I', 'Both approve'],
    ['IF094', 'S063', 'FI3', 'D', 'Both approve'],
    ['IF095', 'S063', 'HC4', 'D', 'Both approve'],
    ['IF096', 'S063', 'NO1', 'D', 'Both approve'],
    ['IF097', 'S063', 'NO5', 'D', 'Both approve'],
    ['IF098', 'S063', 'SC1', 'D', 'Remove'],
    ['IF099', 'S063', 'SC2', 'D', 'Merge'],
    ['IF100', 'S063', 'SC3', 'D', 'Both approve'],
    ['IF101', 'S064', 'FI6', 'D', 'Both approve'],
    ['IF102', 'S064', 'HC6', 'D', 'Both approve'],
    ['IF103', 'S064', 'SC5', 'D', 'Both approve'],
    ['IF104', 'S067', 'SC2', 'D', 'Both approve'],
    ['IF105', 'S068', 'NO3', 'D', 'Both approve'],
    ['IF106', 'S068', 'SC3', 'D', 'Both approve'],
    ['IF107', 'S071', 'HC5', 'D', 'Both approve'],
    ['IF108', 'S071', 'MC2', 'D', 'Both approve'],
    ['IF109', 'S071', 'SC1', 'D', 'Both approve'],
    ['IF110', 'S071', 'SC5', 'D', 'Both approve'],
    ['IF111', 'S072', 'HC1', 'D', 'Both approve'],
    ['IF112', 'S072', 'HC4', 'D', 'Remove'],
    ['IF113', 'S072', 'HC5', 'D', 'Both approve'],
    ['IF114', 'S074', 'FI1', 'D', 'Both approve'],
    ['IF115', 'S075', 'FI6', 'D', 'Both approve'],
    ['IF116', 'S075', 'HC1', 'I', 'Both approve'],
    ['IF117', 'S075', 'SC1', 'D', 'Both approve'],
    ['IF118', 'S076', 'MI3', 'D', 'Both approve'],
    ['IF119', 'S076', 'MI5', 'D', 'Both approve'],
    ['IF120', 'S077', 'NO1', 'D', 'Both approve'],
    ['IF121', 'S077', 'NO5', 'D', 'Both approve'],
    ['IF122', 'S077', 'NO6', 'D', 'Both approve'],
    ['IF123', 'S078', 'SC3', 'D', 'Both approve'],
    ['IF124', 'S078', 'SC5', 'D', 'Merge'],
    ['IF125', 'S081', 'FI5', 'D', 'Both approve'],
    ['IF126', 'S081', 'HC4', 'D', 'Both approve'],
    ['IF127', 'S081', 'MI3', 'D', 'Both approve'],
    ['IF128', 'S081', 'MI4', 'D', 'Both approve'],
    ['IF129', 'S084', 'FI1', 'D', 'Both approve'],
    ['IF130', 'S084', 'FI2', 'D', 'Both approve'],
    ['IF131', 'S084', 'HC2', 'D', 'Both approve'],
    ['IF132', 'S084', 'HC3', 'D', 'Both approve'],
    ['IF133', 'S084', 'SC1', 'D', 'Both approve'],
    ['IF134', 'S084', 'SC2', 'D', 'Both approve'],
    ['IF135', 'S084', 'SC3', 'D', 'Both approve'],
    ['IF136', 'S086', 'MC5', 'D', 'Both approve'],
    ['IF137', 'S086', 'MD2', 'D', 'Both approve'],
    ['IF138', 'S086', 'MD4', 'D', 'Both approve'],
    ['IF139', 'S087', 'MC1', 'D', 'Both approve'],
    ['IF140', 'S093', 'FI3', 'I', 'Both approve'],
    ['IF141', 'S104', 'HC1', 'D', 'Both approve'],
    ['IF142', 'S104', 'HC3', 'D', 'Both approve'],
    ['IF143', 'S104', 'MI1', 'D', 'Both approve'],
    ['IF144', 'S104', 'SC3', 'D', 'Both approve'],
    ['IF145', 'S105', 'HC4', 'D', 'Both approve'],
    ['IF146', 'S105', 'HC5', 'D', 'Both approve'],
    ['IF147', 'S106', 'HC3', 'D', 'Remove'],
    ['IF148', 'S107', 'MI2', 'D', 'Both approve'],
    ['IF149', 'S110', 'FI2', 'D', 'Both approve'],
    ['IF150', 'S110', 'FI3', 'D', 'Both approve'],
    ['IF151', 'S110', 'HC5', 'D', 'Both approve'],
    ['IF152', 'S110', 'HC6', 'D', 'Both approve'],
    ['IF153', 'S110', 'MI1', 'D', 'Both approve'],
    ['IF154', 'S110', 'SC3', 'D', 'Both approve'],
    ['IF155', 'S112', 'FI2', 'D', 'Both approve'],
    ['IF156', 'S112', 'FI3', 'D', 'Both approve'],
    ['IF157', 'S112', 'HC2', 'D', 'Both approve'],
    ['IF158', 'S112', 'HC6', 'D', 'Both approve'],
    ['IF159', 'S112', 'MI3', 'D', 'Both approve'],
    ['IF160', 'S112', 'SC1', 'D', 'Both approve'],
    ['IF161', 'S112', 'SC4', 'D', 'Both approve'],
    ['IF162', 'S117', 'MC2', 'D', 'Both approve'],
    ['IF163', 'S117', 'MC3', 'D', 'Both approve'],
    ['IF164', 'S117', 'NO1', 'D', 'Keep'],
    ['IF165', 'S117', 'NO6', 'D', 'Both approve'],
    ['IF166', 'S120', 'FI3', 'D', 'Both approve'],
    ['IF167', 'S120', 'SC5', 'D', 'Replace'],
    ['IF168', 'S122', 'HC6', 'D', 'Both approve'],
    ['IF169', 'S123', 'FI3', 'D', 'Remove'],
    ['IF170', 'S123', 'MI1', 'D', 'Keep'],
    ['IF171', 'S123', 'MI2', 'D', 'Both approve'],
    ['IF172', 'S126', 'FI4', 'D', 'Both approve'],
    ['IF173', 'S126', 'HC3', 'D', 'Both approve'],
    ['IF174', 'S126', 'HC4', 'D', 'Both approve'],
    ['IF175', 'S126', 'MI4', 'D', 'Merge'],
    ['IF176', 'S129', 'HC3', 'D', 'Both approve'],
    ['IF177', 'S129', 'MI4', 'D', 'Both approve'],
    ['IF178', 'S130', 'FI1', 'D', 'Both approve'],
    ['IF179', 'S130', 'FI3', 'D', 'Keep'],
    ['IF180', 'S130', 'FI5', 'D', 'Both approve'],
    ['IF181', 'S130', 'HC1', 'D', 'Both approve'],
    ['IF182', 'S130', 'HC3', 'D', 'Both approve'],
    ['IF183', 'S130', 'HC6', 'D', 'Both approve'],
    ['IF184', 'S130', 'MC3', 'D', 'Both approve'],
    ['IF185', 'S130', 'MI3', 'D', 'Both approve'],
    ['IF186', 'S131', 'FI1', 'D', 'Both approve'],
    ['IF187', 'S131', 'FI3', 'D', 'Both approve'],
    ['IF188', 'S131', 'FI5', 'D', 'Both approve'],
    ['IF189', 'S131', 'HC1', 'D', 'Both approve'],
    ['IF190', 'S132', 'NO7', 'D', 'Both approve'],
    ['IF191', 'S134', 'FI3', 'D', 'Both approve'],
    ['IF192', 'S135', 'FI4', 'D', 'Both approve'],
    ['IF193', 'S135', 'MI1', 'D', 'Both approve'],
    ['IF194', 'S135', 'MI4', 'D', 'Both approve'],
    ['IF195', 'S135', 'SC1', 'D', 'Both approve'],
    ['IF196', 'S135', 'SC3', 'D', 'Both approve'],
    ['IF197', 'S135', 'SC5', 'D', 'Both approve'],
    ['IF198', 'S136', 'MI3', 'I', 'Both approve'],
    ['IF199', 'S136', 'SC1', 'I', 'Remove'],
    ['IF200', 'S137', 'FI2', 'D', 'Both approve'],
    ['IF201', 'S137', 'FI3', 'D', 'Both approve'],
    ['IF202', 'S137', 'FI5', 'D', 'Both approve'],
    ['IF203', 'S137', 'HC6', 'D', 'Both approve'],
    ['IF204', 'S138', 'MI6', 'D', 'Both approve'],
    ['IF205', 'S138', 'SC3', 'I', 'Both approve'],
    ['IF206', 'S140', 'FI3', 'D', 'Keep'],
    ['IF207', 'S140', 'SC1', 'D', 'Remove'],
    ['IF208', 'S141', 'MI1', 'D', 'Both approve'],
    ['IF209', 'S141', 'MI2', 'D', 'Both approve'],
    ['IF210', 'S143', 'FI3', 'D', 'Both approve'],
    ['IF211', 'S143', 'HC3', 'D', 'Both approve'],
    ['IF212', 'S143', 'HC5', 'D', 'Keep'],
    ['IF213', 'S143', 'MI4', 'D', 'Keep'],
    ['IF214', 'S143', 'SC5', 'D', 'Remove'],
    ['IF215', 'S144', 'FI2', 'D', 'Both approve'],
    ['IF216', 'S144', 'FI5', 'D', 'Both approve'],
    ['IF217', 'S144', 'HC3', 'D', 'Both approve'],
    ['IF218', 'S144', 'HC6', 'D', 'Both approve'],
    ['IF219', 'S144', 'MC3', 'D', 'Both approve'],
    ['IF220', 'S144', 'MC4', 'D', 'Both approve'],
    ['IF221', 'S144', 'MD3', 'D', 'Both approve'],
    ['IF222', 'S144', 'MI3', 'D', 'Replace'],
    ['IF223', 'S144', 'SC5', 'D', 'Both approve'],
]

RETAINED = [
    ['IF001', 'S001', 'MI1', 'E', 'D'],
    ['IF002', 'S005', 'FI1', 'V', 'D'],
    ['IF003', 'S007', 'HC1', 'V', 'D'],
    ['IF004', 'S008', 'SC3', 'C', 'D'],
    ['IF005', 'S009', 'FI2', 'C', 'D'],
    ['IF006', 'S009', 'FI4', 'V', 'D'],
    ['IF007', 'S009', 'FI5', 'M', 'D'],
    ['IF008', 'S009', 'HC2', 'V', 'D'],
    ['IF009', 'S010', 'SC1', 'E', 'D'],
    ['IF010', 'S011', 'NO1', 'E', 'D'],
    ['IF011', 'S011', 'NO5', 'E', 'D'],
    ['IF012', 'S011', 'NO7', 'G', 'D'],
    ['IF013', 'S012', 'NO1', 'G', 'D'],
    ['IF014', 'S012', 'NO5', 'G', 'D'],
    ['IF015', 'S012', 'NO6', 'G', 'D'],
    ['IF016', 'S013', 'MI2', 'E', 'D'],
    ['IF017', 'S013', 'MI3', 'E', 'D'],
    ['IF018', 'S013', 'SC2', 'V', 'D'],
    ['IF019', 'S013', 'SC5', 'V', 'D'],
    ['IF020', 'S014', 'HC3', 'H', 'D'],
    ['IF022', 'S016', 'FI1', 'V', 'D'],
    ['IF023', 'S016', 'FI2', 'V', 'D'],
    ['IF024', 'S016', 'FI3', 'V', 'D'],
    ['IF025', 'S016', 'NO4', 'C', 'D'],
    ['IF026', 'S017', 'MI1', 'E', 'D'],
    ['IF027', 'S017', 'SC1', 'V', 'D'],
    ['IF028', 'S018', 'HC1', 'V', 'D'],
    ['IF029', 'S020', 'HC4', 'G', 'D'],
    ['IF030', 'S020', 'NO1', 'G', 'I'],
    ['IF031', 'S020', 'NO5', 'E', 'I'],
    ['IF032', 'S020', 'SC2', 'E', 'D'],
    ['IF033', 'S022', 'MD2', 'V', 'I'],
    ['IF034', 'S022', 'NO1', 'E', 'D'],
    ['IF035', 'S022', 'SC3', 'V', 'D'],
    ['IF038', 'S027', 'SC3', 'V', 'D'],
    ['IF039', 'S028', 'FI2', 'V', 'D'],
    ['IF040', 'S028', 'FI3', 'V', 'D'],
    ['IF041', 'S028', 'FI5', 'V', 'D'],
    ['IF042', 'S028', 'HC1', 'V', 'D'],
    ['IF043', 'S028', 'HC2', 'C', 'D'],
    ['IF044', 'S028', 'HC6', 'V', 'D'],
    ['IF046', 'S029', 'FI1', 'G', 'D'],
    ['IF047', 'S029', 'FI3', 'G', 'D'],
    ['IF048', 'S030', 'FI1', 'V', 'D'],
    ['IF049', 'S030', 'MC1', 'E', 'D'],
    ['IF050', 'S030', 'MC2', 'E', 'D'],
    ['IF051', 'S042', 'SC1', 'E', 'D'],
    ['IF052', 'S042', 'SC3', 'V', 'D'],
    ['IF053', 'S043', 'FI3', 'V', 'D'],
    ['IF054', 'S043', 'SC3', 'M', 'D'],
    ['IF055', 'S044', 'MC4', 'H', 'D'],
    ['IF056', 'S044', 'NO5', 'E', 'D'],
    ['IF057', 'S044', 'SC2', 'E', 'D'],
    ['IF058', 'S045', 'NO1', 'E', 'D'],
    ['IF059', 'S045', 'NO2', 'E', 'D'],
    ['IF060', 'S045', 'NO5', 'E', 'D'],
    ['IF061', 'S045', 'SC3', 'E', 'D'],
    ['IF063', 'S046', 'FI3', 'E', 'D'],
    ['IF064', 'S047', 'HC1', 'V', 'D'],
    ['IF065', 'S047', 'MI3', 'E', 'D'],
    ['IF066', 'S047', 'NO1', 'E', 'D'],
    ['IF067', 'S047', 'NO5', 'E', 'D'],
    ['IF068', 'S047', 'SC1', 'E', 'D'],
    ['IF069', 'S049', 'HC4', 'V', 'D'],
    ['IF070', 'S050', 'HC1', 'V', 'D'],
    ['IF071', 'S050', 'MC3', 'E', 'D'],
    ['IF072', 'S050', 'MC4', 'E', 'D'],
    ['IF073', 'S050', 'SC5', 'V', 'D'],
    ['IF074', 'S051', 'FI2', 'V', 'D'],
    ['IF075', 'S051', 'FI6', 'M', 'D'],
    ['IF076', 'S053', 'FI7', 'V', 'D'],
    ['IF077', 'S053', 'HC5', 'V', 'D'],
    ['IF078', 'S053', 'HC6', 'V', 'D'],
    ['IF079', 'S053', 'MD1', 'V', 'D'],
    ['IF081', 'S053', 'MI5', 'V', 'D'],
    ['IF082', 'S054', 'HC3', 'H', 'D'],
    ['IF083', 'S054', 'MC4', 'H', 'D'],
    ['IF084', 'S059', 'MI3', 'E', 'D'],
    ['IF085', 'S060', 'FI2', 'V', 'D'],
    ['IF086', 'S060', 'HC4', 'V', 'D'],
    ['IF087', 'S060', 'MI1', 'V', 'D'],
    ['IF088', 'S060', 'MI2', 'V', 'D'],
    ['IF089', 'S061', 'HC5', 'V', 'D'],
    ['IF090', 'S061', 'HC6', 'V', 'D'],
    ['IF091', 'S061', 'NO1', 'M', 'D'],
    ['IF092', 'S061', 'NO2', 'E', 'D'],
    ['IF093', 'S061', 'NO5', 'E', 'D'],
    ['IF094', 'S063', 'FI3', 'V', 'D'],
    ['IF095', 'S063', 'HC4', 'V', 'D'],
    ['IF096', 'S063', 'NO1', 'E', 'D'],
    ['IF097', 'S063', 'NO5', 'E', 'D'],
    ['IF100', 'S063', 'SC3', 'V', 'D'],
    ['IF101', 'S064', 'FI6', 'V', 'D'],
    ['IF102', 'S064', 'HC6', 'V', 'D'],
    ['IF103', 'S064', 'SC5', 'V', 'D'],
    ['IF104', 'S067', 'SC2', 'V', 'D'],
    ['IF105', 'S068', 'NO3', 'E', 'D'],
    ['IF106', 'S068', 'SC3', 'E', 'D'],
    ['IF107', 'S071', 'HC5', 'V', 'D'],
    ['IF108', 'S071', 'MC2', 'E', 'D'],
    ['IF109', 'S071', 'SC1', 'V', 'D'],
    ['IF110', 'S071', 'SC5', 'V', 'D'],
    ['IF111', 'S072', 'HC1', 'V', 'D'],
    ['IF113', 'S072', 'HC5', 'V', 'D'],
    ['IF114', 'S074', 'FI1', 'V', 'D'],
    ['IF115', 'S075', 'FI6', 'V', 'D'],
    ['IF116', 'S075', 'HC1', 'V', 'I'],
    ['IF117', 'S075', 'SC1', 'V', 'D'],
    ['IF118', 'S076', 'MI3', 'E', 'D'],
    ['IF119', 'S076', 'MI5', 'E', 'D'],
    ['IF120', 'S077', 'NO1', 'G', 'D'],
    ['IF121', 'S077', 'NO5', 'G', 'D'],
    ['IF122', 'S077', 'NO6', 'G', 'D'],
    ['IF123', 'S078', 'SC3', 'V', 'D'],
    ['IF125', 'S081', 'FI5', 'V', 'D'],
    ['IF126', 'S081', 'HC4', 'V', 'D'],
    ['IF127', 'S081', 'MI3', 'E', 'D'],
    ['IF128', 'S081', 'MI4', 'E', 'D'],
    ['IF129', 'S084', 'FI1', 'E', 'D'],
    ['IF130', 'S084', 'FI2', 'E', 'D'],
    ['IF131', 'S084', 'HC2', 'E', 'D'],
    ['IF132', 'S084', 'HC3', 'V', 'D'],
    ['IF133', 'S084', 'SC1', 'V', 'D'],
    ['IF134', 'S084', 'SC2', 'E', 'D'],
    ['IF135', 'S084', 'SC3', 'E', 'D'],
    ['IF136', 'S086', 'MC5', 'E', 'D'],
    ['IF137', 'S086', 'MD2', 'G', 'D'],
    ['IF138', 'S086', 'MD4', 'G', 'D'],
    ['IF139', 'S087', 'MC1', 'E', 'D'],
    ['IF140', 'S093', 'FI3', 'V', 'I'],
    ['IF141', 'S104', 'HC1', 'V', 'D'],
    ['IF142', 'S104', 'HC3', 'V', 'D'],
    ['IF143', 'S104', 'MI1', 'V', 'D'],
    ['IF144', 'S104', 'SC3', 'V', 'D'],
    ['IF145', 'S105', 'HC4', 'V', 'D'],
    ['IF146', 'S105', 'HC5', 'V', 'D'],
    ['IF148', 'S107', 'MI2', 'E', 'D'],
    ['IF149', 'S110', 'FI2', 'C', 'D'],
    ['IF150', 'S110', 'FI3', 'C', 'D'],
    ['IF151', 'S110', 'HC5', 'C', 'D'],
    ['IF152', 'S110', 'HC6', 'C', 'D'],
    ['IF153', 'S110', 'MI1', 'V', 'D'],
    ['IF154', 'S110', 'SC3', 'V', 'D'],
    ['IF155', 'S112', 'FI2', 'V', 'D'],
    ['IF156', 'S112', 'FI3', 'V', 'D'],
    ['IF157', 'S112', 'HC2', 'V', 'D'],
    ['IF158', 'S112', 'HC6', 'V', 'D'],
    ['IF159', 'S112', 'MI3', 'E', 'D'],
    ['IF160', 'S112', 'SC1', 'E', 'D'],
    ['IF161', 'S112', 'SC4', 'E', 'D'],
    ['IF162', 'S117', 'MC2', 'E', 'D'],
    ['IF163', 'S117', 'MC3', 'E', 'D'],
    ['IF164', 'S117', 'NO1', 'G', 'D'],
    ['IF165', 'S117', 'NO6', 'E', 'D'],
    ['IF166', 'S120', 'FI3', 'V', 'D'],
    ['IF167', 'S120', 'SC3', 'V', 'D'],
    ['IF168', 'S122', 'HC6', 'V', 'D'],
    ['IF170', 'S123', 'MI1', 'V', 'D'],
    ['IF171', 'S123', 'MI2', 'V', 'D'],
    ['IF172', 'S126', 'FI4', 'V', 'D'],
    ['IF173', 'S126', 'HC3', 'V', 'D'],
    ['IF174', 'S126', 'HC4', 'G', 'D'],
    ['IF176', 'S129', 'HC3', 'V', 'D'],
    ['IF177', 'S129', 'MI4', 'E', 'D'],
    ['IF178', 'S130', 'FI1', 'V', 'D'],
    ['IF179', 'S130', 'FI3', 'V', 'D'],
    ['IF180', 'S130', 'FI5', 'V', 'D'],
    ['IF181', 'S130', 'HC1', 'V', 'D'],
    ['IF182', 'S130', 'HC3', 'V', 'D'],
    ['IF183', 'S130', 'HC6', 'V', 'D'],
    ['IF184', 'S130', 'MC3', 'E', 'D'],
    ['IF185', 'S130', 'MI3', 'E', 'D'],
    ['IF186', 'S131', 'FI1', 'C', 'D'],
    ['IF187', 'S131', 'FI3', 'C', 'D'],
    ['IF188', 'S131', 'FI5', 'C', 'D'],
    ['IF189', 'S131', 'HC1', 'V', 'D'],
    ['IF190', 'S132', 'NO7', 'E', 'D'],
    ['IF191', 'S134', 'FI3', 'C', 'D'],
    ['IF192', 'S135', 'FI4', 'M', 'D'],
    ['IF193', 'S135', 'MI1', 'E', 'D'],
    ['IF194', 'S135', 'MI4', 'E', 'D'],
    ['IF195', 'S135', 'SC1', 'E', 'D'],
    ['IF196', 'S135', 'SC3', 'E', 'D'],
    ['IF197', 'S135', 'SC5', 'V', 'D'],
    ['IF198', 'S136', 'MI3', 'U', 'I'],
    ['IF200', 'S137', 'FI2', 'V', 'D'],
    ['IF201', 'S137', 'FI3', 'V', 'D'],
    ['IF202', 'S137', 'FI5', 'V', 'D'],
    ['IF203', 'S137', 'HC6', 'V', 'D'],
    ['IF204', 'S138', 'MI6', 'E', 'D'],
    ['IF205', 'S138', 'SC3', 'V', 'I'],
    ['IF206', 'S140', 'FI3', 'V', 'D'],
    ['IF208', 'S141', 'MI1', 'E', 'D'],
    ['IF209', 'S141', 'MI2', 'E', 'D'],
    ['IF210', 'S143', 'FI3', 'V', 'D'],
    ['IF211', 'S143', 'HC3', 'E', 'D'],
    ['IF212', 'S143', 'HC5', 'V', 'D'],
    ['IF213', 'S143', 'MI4', 'E', 'D'],
    ['IF215', 'S144', 'FI2', 'V', 'D'],
    ['IF216', 'S144', 'FI5', 'V', 'D'],
    ['IF217', 'S144', 'HC3', 'H', 'D'],
    ['IF218', 'S144', 'HC6', 'V', 'D'],
    ['IF219', 'S144', 'MC3', 'E', 'D'],
    ['IF220', 'S144', 'MC4', 'H', 'D'],
    ['IF221', 'S144', 'MD3', 'V', 'D'],
    ['IF222', 'S144', 'FI1', 'E', 'D'],
    ['IF223', 'S144', 'SC5', 'V', 'D'],
]

ROLE_EDITS = {
    'IF007': 'C',
    'IF009': 'V',
    'IF010': 'G',
    'IF011': 'G',
    'IF034': 'G',
    'IF051': 'V',
    'IF149': 'V',
    'IF150': 'V',
    'IF151': 'V',
    'IF152': 'V',
}

SUPPLEMENT = [
    ['SUP001', 'S006', 'HC2', 'C', 'D'],
    ['SUP002', 'S015', 'SC2', 'C', 'D'],
    ['SUP003', 'S026', 'HC1', 'G', 'D'],
    ['SUP004', 'S056', 'MI1', 'G', 'D'],
    ['SUP005', 'S065', 'HC4', 'G', 'D'],
    ['SUP006', 'S069', 'FI3', 'V', 'D'],
    ['SUP007', 'S070', 'FI3', 'V', 'D'],
    ['SUP008', 'S090', 'HC2', 'G', 'D'],
    ['SUP009', 'S090', 'HC4', 'G', 'D'],
    ['SUP010', 'S092', 'HC4', 'G', 'D'],
    ['SUP011', 'S108', 'MI3', 'C', 'D'],
    ['SUP012', 'S109', 'HC6', 'C', 'D'],
    ['SUP013', 'S111', 'HC4', 'G', 'D'],
    ['SUP014', 'S111', 'MI3', 'C', 'D'],
    ['SUP015', 'S111', 'NO5', 'G', 'D'],
    ['SUP016', 'S133', 'SC3', 'G', 'D'],
    ['SUP017', 'S133', 'FI3', 'G', 'D'],
]

AUDIT_EDITS = {
    'IF033': [
    'FI3',
    'C',
],
    'IF048': [
    'FI3',
    'V',
],
    'IF061': [
],
    'IF084': [
],
    'IF094': [
    'FI3',
    'V',
],
    'IF104': [
],
    'IF135': [
    'SC3',
    'E',
],
    'IF190': [
    'NO5',
    'G',
],
    'IF198': [
],
    'IF205': [
],
    'IF211': [
],
}

COVERAGE = [
    ['COV001', 'S011', 'MC3', 'G', 'D'],
    ['COV002', 'S014', 'MI1', 'C', 'D'],
    ['COV003', 'S022', 'HC3', 'G', 'D'],
    ['COV004', 'S022', 'HC6', 'C', 'D'],
    ['COV005', 'S042', 'MI3', 'C', 'D'],
    ['COV006', 'S044', 'MI3', 'C', 'D'],
    ['COV007', 'S060', 'NO5', 'G', 'D'],
    ['COV008', 'S067', 'HC4', 'C', 'D'],
    ['COV009', 'S086', 'MI3', 'G', 'D'],
    ['COV010', 'S087', 'HC1', 'G', 'D'],
    ['COV011', 'S087', 'FI5', 'G', 'D'],
    ['COV012', 'S104', 'FI3', 'V', 'D'],
    ['COV013', 'S108', 'HC4', 'C', 'D'],
    ['COV014', 'S137', 'SC3', 'V', 'D'],
    ['COV015', 'S140', 'HC2', 'C', 'D'],
]

REPEATS = [
    ['S011', 'S012'],
    ['S017', 'S018'],
    ['S027', 'S036'],
    ['S042', 'S144'],
    ['S045', 'S063'],
    ['S048', 'S062'],
    ['S049', 'S065'],
    ['S059', 'S061'],
    ['S066', 'S067'],
    ['S069', 'S070'],
    ['S080', 'S082'],
    ['S086', 'S092'],
    ['S087', 'S091'],
    ['S090', 'S095'],
    ['S104', 'S105'],
    ['S108', 'S111'],
]

GENDER = {
    'Male': 75,
    'Female': 34,
}

INDUSTRY = {
    'Technology, software and digital platforms': 41,
    'Fashion, consumer goods and retail': 8,
    'Engineering, energy and industrial systems': 4,
    'Finance, banking and investment': 7,
    'Business support, consulting and economic development': 23,
    'Education, training and career services': 13,
    'Housing, real estate and leasing': 4,
    'Tourism, sports and recreation': 4,
    'Health and life sciences': 7,
    'Marketing, media and creative services': 4,
    'Food and beverage': 2,
    'Mixed sectors': 1,
}

EPISODES = [
    ['S001', 'R001', 5458, 29751, '419a1dcdd164aaeba53a1f0f39ad977e8b07545addb7f5ff030026d55b59d608', {}],
    ['S002', 'R002', 4755, 27226, 'ce62accb0982354b9d43d73fc1ce3aa3ade1632d1ba8a80b44ab35c0378a7902', {}],
    ['S005', 'R003', 4975, 28253, 'b60766d7aaa72f5a5243a262dc136f53d46f82f547f472901f1d2936502e461b', {'MI': 1, 'HC': 1, 'FI': 3}],
    ['S006', 'R004', 4351, 25256, 'fd70c9fe97c65860ef2062e03871a1d5d14394160c54c9a8fa869e3986f78beb', {'HC': 4, 'FI': 1}],
    ['S007', 'R005', 6878, 38112, '77ec2ae2910c0871225b67c85390b060e6a816c4d9b57f825dd029910c4f0499', {'MI': 2, 'HC': 2}],
    ['S008', 'R006', 4593, 25204, 'aab7a305c9e85904fa4d86fe31d51975b04ae117bae3cdcb1b541f61567c63d3', {'HC': 1, 'SC': 2}],
    ['S009', 'R007', 6779, 37729, '9aae485eb99b4e9c0fb75932c17d3ccc2965214e7b8d5ae6e237e2ec0403da3f', {'MI': 1, 'SC': 1}],
    ['S010', 'R008', 5337, 28980, '1e9b064c74e374d066072239f74b966db7c731ae80e5cd96b300bdafcf0ed095', {}],
    ['S011', 'R009', 6065, 32772, '7d7cf37d23ee3911b24092173490a08bcbf52b7aa7e0a01436e19204b10c067e', {'MC': 3, 'NO': 1}],
    ['S012', 'R009', 3991, 21802, '483b401897b028f0183971d5f09475d3fa21683dc16d2a9dc4bfadf379f9cdca', {}],
    ['S013', 'R010', 4880, 26059, '1fb969ac4a7b1c1d00aa67a97d4726ffb34c1af774ea4e249a32928956eb72e6', {'MC': 2}],
    ['S014', 'R011', 7906, 42495, '22718e62b11169d3f850a2b20224363955cf8c701a7acd8b2675113116c9606d', {'MI': 3, 'HC': 3}],
    ['S015', 'R012', 7834, 44218, 'e47c40bba0dd35e72ad5a02986f4833929b732e4ceff5d34dd93f05431ed6186', {'HC': 2, 'SC': 1}],
    ['S016', 'R013', 5348, 29086, 'fe91e2fdccf15301ae9e887baae8237d1122e8d3e23a55893c10971c37f2f292', {'FI': 5}],
    ['S017', 'R014', 3769, 21021, 'ac169635a8ab56672769cb68351a25acfd759e99de0bd80edd24c1b047a33f07', {'SC': 1}],
    ['S018', 'R014', 3917, 21321, '998bff42523be8b5c5405290c404937e07e1ef02858a07835070f0304b5c8a76', {'HC': 4, 'SC': 2, 'FI': 1}],
    ['S019', 'R015', 5239, 28684, '002ef926be5a74bb455ba0ae64938d652103e55a84c8baa6a21f17aae1f2b462', {}],
    ['S020', 'R016', 4424, 24302, 'f6f41fec02bfce1aaf40354a3adc111d72af3a72a0fbf3056e6b98fbe0b02de8', {'MI': 3, 'HC': 1}],
    ['S021', 'R017', 5682, 30696, 'f43ec19f1f4455bbf1345cf5180904da50f662088edff9213b8ee26cd31a35a3', {'MI': 1, 'HC': 2}],
    ['S022', 'R018', 5006, 27425, 'db6ddf6345972f64bc41671feb09867d0324275e5fdf251037da43d49da2acf4', {'MC': 1, 'HC': 2, 'NO': 1}],
    ['S023', 'R019', 14584, 81139, '08a63704f549c086b50710159b53d92b73894d3f0d6137348a1f0479b99a2195', {'MI': 3, 'MC': 1, 'FI': 1}],
    ['S024', 'R020', 4891, 26318, '39186ceb6d9132fc77b6c5cd7ee453768936fa20f571ab4b920a7f9e34a15204', {'MC': 3}],
    ['S026', 'R021', 5443, 29835, '3a6943bbc3b39f0ab18f2ceea803393abdbc97b904c7a2bb04f334b79e5bad39', {'MI': 1, 'HC': 2}],
    ['S027', 'R022', 4624, 24835, '4e643f5bded4b14d471c32f4f49c0ea450a8958602110e8eebc30df9792c0eaa', {'MI': 4, 'HC': 1}],
    ['S028', 'R023', 6177, 33375, '67d5a072c439f6cad97e0422ab2f30bb1fd72f196e6e6bb606a11253ada89d2f', {'HC': 7, 'FI': 1}],
    ['S029', 'R024', 5503, 31042, '96653b8c827da4d8ec474a4200fb473b7c2e46c6873f7988fc891cdcf5bf5e8c', {}],
    ['S030', 'R025', 4009, 22645, '4417c7c5ba25bd8e2ac824d38d2404bea58ee52fa02023b4e285f3ab7a6a0cf3', {'FI': 1}],
    ['S032', 'R026', 5149, 30928, 'b88a925e43c6ce43d93b7a05441d06de3573a3103cf567702267b5cc21b655e4', {'MI': 2}],
    ['S034', 'R027', 3704, 21469, '1e5f724d984a1462eb7fec09706320fcf68914648d55ce9fe48a1c4e63a7e945', {'MI': 2}],
    ['S036', 'R022', 3970, 21031, 'b2c900f1aaec663d40958bb72eedce733685769a3db4657dc2a5b830e70aece9', {}],
    ['S042', 'R028', 5196, 27307, '9cafc5c98a0423cee08d9aa20153a8ad9fa44ddae2c674f662609c585afec804', {'MI': 1}],
    ['S043', 'R029', 6833, 36542, '7d968d008e9bc8e642838e83eb2068ff44144126e8168b4ca32f501d48c3a025', {'MI': 1, 'HC': 1, 'FI': 1}],
    ['S044', 'R030', 7365, 39430, 'e59fa8a48816e4968e4944d2727f8387ff8800b3ebb79a5e3a54e52ca12dbcfb', {'MI': 6}],
    ['S045', 'R031', 5410, 29283, '5e3371b67f28b32a51cd30862b213da4dd93511f7a26db0d12ac0ca101ad51a2', {}],
    ['S046', 'R032', 6559, 34743, 'bd840ad345a9d818709b9dda733c87c5e2eb727b28fd82f374667510775d9724', {'MI': 1, 'HC': 2, 'SC': 1, 'FI': 1}],
    ['S047', 'R033', 5889, 31443, 'd74aaebf81118eb6edd10478fae69000dc4871824c09c790cbc75d103a89ad2c', {'MI': 1, 'MC': 1, 'HC': 1}],
    ['S048', 'R034', 4737, 26701, '3eee10a0fd557fed21824c9abd8c6abfbf8d3353ac70c3f894243c644ddca3bb', {'MC': 1, 'HC': 1}],
    ['S049', 'R035', 5820, 32468, '92da8ed0b8daab22f607b33ab05d055501f7f22363e3a0a1add0b33b661d3c77', {'HC': 3}],
    ['S050', 'R036', 7666, 40882, '42cf39a02c9f3dc7b208b9d35a2ea8b1f425341e4f3ea9519fe75cdf05858c48', {'MC': 1, 'HC': 4}],
    ['S051', 'R037', 4968, 27338, '90ff8c934c68c7d45dab1ab8e6360e52ea2399bdf943cc1cfbfac51d608de871', {'HC': 1}],
    ['S052', 'R038', 6924, 37109, 'e475c34d794f6bd40f5fefc89b13d5c5c7a020474246cc4d7b5693f6d9882b97', {'HC': 1}],
    ['S053', 'R039', 5726, 31039, 'c9019fe1991428f9c3c2af475d38d70489512ec1ff7b2f0bfba14f75c34f4a49', {'HC': 2}],
    ['S054', 'R040', 5491, 28894, '9a2b03909d56a9b0a708fdd24c4eb6410df25f16304695b01795bc614fc8b55e', {}],
    ['S056', 'R041', 6252, 33939, '120796806de357ed4656137dbce6d122a71c66982ed7e4adaa4333258dc3013a', {'MI': 5, 'HC': 7, 'SC': 1}],
    ['S059', 'R042', 7367, 39084, 'e046222f9557959cfa5de3271f6d15c385af0f0b8af0dc9eb02219fa8bbebc2b', {'MI': 1, 'HC': 1, 'SC': 1}],
    ['S060', 'R043', 7596, 40999, '5aa12326a95d64b0865fe50d201745474ca20d41699d600687cc9be4a230ed32', {'MI': 3, 'HC': 3, 'NO': 1}],
    ['S061', 'R042', 5344, 28767, '42f33a0fc6f55b4f6b55b17d73adb48ba1c4f3f303b71e4dcd706b7402739ceb', {'MI': 1, 'HC': 2, 'SC': 1}],
    ['S062', 'R044', 3272, 18457, '3adcc016d86a35c327918920cd2a6cc8a093202320e1ad5871edb59d5c047dcc', {}],
    ['S063', 'R031', 5828, 31064, '706b2a3f57078eb20a878d53891324e078705d306e0cf809d57fca25902846c8', {'HC': 2, 'SC': 1}],
    ['S064', 'R045', 5084, 28098, 'b9c40a5b514fba62134a1afe7f2edf4e2252c683a0e04faa0a925dce1f3853da', {}],
    ['S065', 'R035', 5444, 30177, '4a89c21793018c07e75a190238685d2b3378111c052d68f2387d78f59f635417', {'HC': 6}],
    ['S066', 'R046', 5965, 31911, '5882df96e0b4d48fce0a70ff134852d1acd2909b87d36b87c77293e87621f04d', {'MI': 1, 'HC': 1}],
    ['S067', 'R046', 5213, 27637, '1c2e127b14de414b859c194e401789ca51081d32db58ba0011ec38c3eb03871d', {'HC': 3}],
    ['S068', 'R047', 6167, 32838, 'df94a32d729e8bc0b42ea0b7e810ee39668503a99d599dfda827ededebd88306', {'SC': 1}],
    ['S069', 'R048', 4801, 26782, '9c452fba1f775ab3e8768109b500655895dcbbde2f4566a1c5dd4c257bb53784', {'MI': 1, 'HC': 1, 'FI': 2}],
    ['S070', 'R048', 4642, 25972, '794a3163f64937d4e220df30098757f274d9d372170c637800cb2e65e7455677', {'HC': 1}],
    ['S071', 'R049', 7659, 40516, '75988960df5edeb0d87e6b91e57277a8c149558dcf3185426073d3e4e409e83c', {'MI': 1, 'HC': 2}],
    ['S072', 'R050', 6242, 34668, '20113130722f4fa5c080807c75440d3b269f4c5c08249400e9d0f9f430c2333c', {'HC': 2}],
    ['S073', 'R051', 5967, 32810, '67a3671b1e24490896afe918ea973d805264c138a08ae1a7253ac0cb1bca78dd', {'MI': 1, 'MC': 1}],
    ['S074', 'R052', 5705, 32025, '05c8259406adb88df8f78e0628aedf99ad75ecc016eca451a809dcebf956d9de', {'HC': 1}],
    ['S075', 'R053', 7451, 40294, '4eaadf79767d7d8c40d60461a52f7afb1d1c7c6a915a6d5185662851a03efe4c', {'MI': 1, 'HC': 1}],
    ['S076', 'R054', 7111, 39944, '5e4e60919a29373cfe90ed50dcff9d0884ee542e7e2f965b9c0532ddc0164814', {'MI': 1}],
    ['S077', 'R055', 6684, 36357, '4198fd0fc15c0fbb79b92463067583847550d9e91b69d144b052048e62dc13bb', {'MI': 2, 'NO': 4}],
    ['S078', 'R056', 6481, 35187, 'd7e650bfd4673249e05e1347cad20c6867339114f42625d65dfef945ebe90ccd', {'SC': 2}],
    ['S080', 'R057', 5425, 29742, '5b5ec5b4d412899820f06bff8e27f7988ea925938e2ca02030a219fcaf8be988', {'MC': 1}],
    ['S081', 'R058', 5755, 31263, '362227182072f71e2776f3e27d7b3a83f5c8c117a033a9cf9d07a60f32abb259', {'HC': 1, 'FI': 2}],
    ['S082', 'R057', 4862, 26811, '19d15492feafb8b747e3b462c7eb71515edf99a2680702e83b4a3c041cb0c1e8', {'HC': 1}],
    ['S083', 'R059', 4507, 25344, 'eb017fac4597e4e47602bed0d13a2162f2734c4bf89e2522a6e766edfe3ebb0c', {'MI': 2, 'MC': 1}],
    ['S084', 'R060', 4580, 25790, 'dbf71b30ceebabd42dbe602947e07e8bf477caa9d372ceb8c185709b0f3a3af9', {'HC': 3, 'SC': 1, 'FI': 1}],
    ['S085', 'R061', 3971, 21941, '9f87e2a22d8bc580ea364d7aabd60dcbf29f76d8b7fc08b4e7adb6d8db8d5480', {}],
    ['S086', 'R062', 4381, 24788, '9aeea2cc6d60c1abc6db78478abf43c9b530d6f6c8c5ecc8440484219ff62ecb', {'MI': 2, 'HC': 1, 'FI': 3}],
    ['S087', 'R063', 5236, 28102, '42c11c72f3a1dac52c0c57e74d87afc8a3d9291bfd8758c53a1f91e7487e033e', {'HC': 1, 'FI': 3}],
    ['S088', 'R064', 4284, 23832, '309309c5b8d9ca69170835a72a4668b215418f6aa8a7d7512a092d92b5030234', {'HC': 1}],
    ['S089', 'R065', 5699, 31265, '86e1c58083843262fff18ca14c9829a92c8775d8ac79f02b4095b1afde78acef', {'MI': 1, 'FI': 1}],
    ['S090', 'R066', 3665, 19830, '2b98b645c80a51ce530f1903c8e8c16ed43be8885d047a688d545415d8ec08e3', {'MI': 2, 'HC': 4, 'FI': 3}],
    ['S091', 'R063', 2952, 15912, 'bcb3624b733413ba2410c2afacc0111eaf41e35b7d6495ed8e2aa919f88040d5', {'MI': 1}],
    ['S092', 'R062', 4844, 27137, 'd8a5163121f558913f37379c1a80a06aa52d94b916a9bcd35555306a312050c9', {'MI': 1, 'HC': 1}],
    ['S093', 'R067', 5221, 27536, '3b7cf62e691fd182c91f97f5d5d05d647d4dd614a8889c40cd41e6db347c05ac', {'MC': 2, 'HC': 2}],
    ['S094', 'R068', 3239, 17815, '64336999dfc5f777b5cdd0fe84d2e64bc8d541698923b449de9c5e838d3332f5', {}],
    ['S095', 'R066', 4430, 24291, 'c93232d73a8bcae8374729f9e55f51ca70a0960acc509c144601312ba5f08b94', {'MI': 1, 'HC': 7}],
    ['S096', 'R069', 6024, 34091, '376141f21e1cb1fc776ea061ece179389bbb7a1ccc867104bf52e433f83d1f52', {}],
    ['S101', 'R070', 4540, 25379, '37fcc9e68b4c7d9f854e991153a2c8c1201bf76f18dc9521e1a029e5131c62aa', {}],
    ['S102', 'R071', 4152, 24057, '94f265cd3c6b99e5446b548dc73ebd70dc7e6d2dcfa1c7cbf2b6a0377d27e50f', {}],
    ['S104', 'R072', 5247, 28827, '053433a8cec8d9874bb8d0eafd5750d1d68d93e3155c6939cb95f7bf4876d67e', {'HC': 1, 'FI': 1}],
    ['S105', 'R072', 4147, 22722, '625c5c04bc3d97f914c72b7b9ee2c3f8b1c547ab124d6dedf67bba64d5bcd9ca', {'HC': 6}],
    ['S106', 'R073', 5135, 29947, '80630eda18433bf8a670681a1a3783eddbefc9f55e0fc250477b252ec1f7cc7a', {'MI': 3}],
    ['S107', 'R074', 6069, 32242, '723091f7244e7b636769e20ec0de292146dbdf76429b7567c77f87a09413f77b', {'MI': 2}],
    ['S108', 'R075', 4083, 22739, 'b52fb14153db8f24e58c72dfcbf166794ad1025dda857d4c62b3289cfa793f20', {'MI': 3, 'MC': 3, 'HC': 7}],
    ['S109', 'R076', 5726, 31830, 'da4dd2f75e91b96fb82740d683ad7ba48faca8f2992736c743d90b6be0f96fd1', {'HC': 3}],
    ['S110', 'R077', 4954, 26901, 'dd4ee6b67cb33763a35b10d4d91232519603d3a6655fc12a4f5ccc74280befa0', {}],
    ['S111', 'R075', 3668, 20585, '1d9eef49c0c7965be9a7c59333b36634ea6300cb2d5e0a3fdb131b117bb7eb34', {'MI': 3, 'HC': 2}],
    ['S112', 'R078', 4725, 24996, 'fe70c35aa565b08d55f953e91b25ef3cb57615cd4bee8a7d3fb820526a1ec18d', {}],
    ['S113', 'R079', 4897, 26776, 'b45b9636ab75698096a422fbcf10f43f07c043992a061e21dfa17e6812c5923a', {}],
    ['S114', 'R080', 4578, 24947, 'c450e3981c49fa0b9d742c8fd40b2e9b7816d586b4fe58148c8fbbf3c8bbf2aa', {}],
    ['S115', 'R081', 5017, 28018, 'a75b85095e88316c43fe14cc456cf490347ce106be26ae61cfa00576d4ccaefb', {'HC': 1}],
    ['S117', 'R082', 4553, 24235, 'b319b89d572b169be58bcbb3349ca89c570a03416afaa3056f8f1839c7d0c09c', {'MI': 1, 'MC': 3, 'FI': 1}],
    ['S118', 'R083', 6236, 34293, '8eaca25b3f1adf00ca513ffce02f4d5807890786b5febede5d18cf975ae2ea24', {'MI': 1}],
    ['S119', 'R084', 6552, 35579, 'aedb9db29004824888566ada57d4e883d9046180f12abd1372ad8147b92f3b8a', {'MI': 2}],
    ['S120', 'R085', 4971, 26697, 'a1355eecf74429c36db44a00775f3fd2aa83782d8f54e191adaed55a3b65d7e2', {'FI': 1}],
    ['S122', 'R086', 5368, 29162, '108e1d6272624fe02b98c74f9459b0d29e98337fa90435413ed0973a97342134', {'MC': 1, 'HC': 2}],
    ['S123', 'R087', 4842, 26819, '6b7126e49db699537ec2568d3d982d1aa865d1d0088ca03cbbd44ba6a41524b3', {}],
    ['S125', 'R088', 5711, 33103, '1c4b5b52ea0736d17554e16296c471a9f1791e87c179812d2c298447aa419e48', {'SC': 1}],
    ['S126', 'R089', 5947, 34925, '24697f45919760bb9874602538fbadfcf21b0d4a290fa7116a457884a742231f', {'HC': 1}],
    ['S127', 'R090', 5238, 29510, '31743250f6a861f43f9e4e44a710e323cbb6f6a10d4a3571d88df158cfd5409c', {}],
    ['S129', 'R091', 11486, 61311, '09885e9d1495c3d4dab5fdae276b50976ed9ebd411062acf1e4b617354c550ba', {'HC': 6}],
    ['S130', 'R092', 3986, 22468, '4e5be721b4d8c610a059e38d9a5d3ca1a134a8c0fe8f01a7b23f7fbfb5494510', {}],
    ['S131', 'R093', 6557, 35212, '935fdb2e0196bfca9b50e6ecf8dca5970ad1631c718fd85b7460f95d070f92eb', {'FI': 1}],
    ['S132', 'R094', 5796, 33190, 'ca8529c0358a83671c13ee254d1f4e72b0a1f260fe70030d790095e9a731656a', {'MI': 1, 'HC': 2}],
    ['S133', 'R095', 5953, 34731, '4725b3114524328cd06c772570fc7fb343e94dd8fd63fd61a753d10fc12a13ea', {'SC': 2}],
    ['S134', 'R096', 7373, 40649, 'd400136bf40396b8a6f6d14a3a5de920c6aff5c836a1945cdfdf291cb7716ac9', {'HC': 4}],
    ['S135', 'R097', 6164, 33321, 'e70b117fa4a1011b22d33b4b8d32ad779e7f4dd1e53e93f9d9e2a7c134a7f393', {'HC': 1}],
    ['S136', 'R098', 5438, 31263, '7d30a57ea51b5dc7ed3cdc2c3ec9abedc4ed43556f4b5323024ea5f9f4b47835', {'MI': 1, 'HC': 1}],
    ['S137', 'R099', 6094, 33836, 'befa6398823f632ff3e1e157c92123a84c20a4e59b5496e14fe31a87f72424b5', {'SC': 1, 'FI': 1}],
    ['S138', 'R100', 6883, 36890, 'abeacb97771f03595d414714911ac64d0f7419c5367d14f1a51adf9b5c78919a', {'MI': 3}],
    ['S140', 'R101', 5659, 31911, 'c96d9b0809c1af6a2bd03ee8a48a0cfeff063573ffb6df5b157cba7d0b11181e', {'MC': 1, 'HC': 3, 'FI': 1}],
    ['S141', 'R102', 5433, 30000, '09fc8c0d1880bbd96504f9bdd198d1852945f59887dc6e63a6bc4c0fa3acd8db', {}],
    ['S143', 'R103', 6044, 32523, '6d782441e763d5f72045dab4acd844511c453388ba4cf859e5fb60923aa07b10', {'MI': 1, 'HC': 1}],
    ['S144', 'R028', 5521, 29703, '8cc8d78487801300fdb670b4b232b17f19d0f32d68cff50e06a1210d5d4a1c22', {'MI': 3, 'FI': 5}],
]

FIRST_CLUSTERS = [
    {'AA': 1},
    {'AA': 1},
    {'AA': 1},
    {'AA': 1},
    {'AD': 1, 'AA': 3},
    {'AA': 1},
    {'AA': 3},
    {'AA': 3},
    {'AA': 4},
    {'AA': 1, 'AD': 1},
    {'AA': 4},
    {'AA': 2},
    {'AA': 1},
    {'AA': 4},
    {'AA': 3},
    {'DD': 1},
    {'DA': 1, 'AA': 1},
    {'AA': 6, 'AD': 1},
    {'AA': 2},
    {'DD': 1, 'AA': 2},
    {'AA': 2},
    {'AD': 1, 'AA': 1},
    {'AA': 3},
    {'AA': 4},
    {'AD': 1, 'AA': 1},
    {'AA': 5},
    {'AA': 1},
    {'AA': 4},
    {'AA': 2},
    {'AA': 5, 'DD': 1},
    {'AA': 2},
    {'AA': 1},
    {'AA': 4},
    {'AA': 4, 'AD': 1},
    {'AA': 5, 'AD': 2},
    {'AA': 3},
    {'AA': 1},
    {'AA': 2},
    {'AA': 4},
    {'AA': 2, 'DD': 1},
    {'AA': 1},
    {'AA': 3},
    {'AA': 2},
    {'AA': 3},
    {'AA': 1, 'DD': 1},
    {'AA': 4},
    {'AA': 7},
    {'AA': 3},
    {'AA': 1},
    {'AA': 1},
    {'AA': 4},
    {'AA': 2},
    {'DD': 1},
    {'AA': 1},
    {'AA': 6},
    {'AA': 7},
    {'AA': 3, 'AD': 1},
    {'AA': 1, 'DD': 1},
    {'AA': 1},
    {'AD': 1, 'DA': 1, 'AA': 1},
    {'AA': 3, 'AD': 1},
    {'AA': 2},
    {'AA': 7, 'DA': 1},
    {'AA': 4},
    {'AA': 1},
    {'AA': 1},
    {'AA': 6},
    {'AA': 1, 'DA': 1},
    {'AA': 4},
    {'AA': 2},
    {'AD': 2},
    {'AA': 2},
    {'AA': 2, 'DA': 3},
    {'AA': 8, 'DA': 1},
]

SECOND_CLUSTERS = [
    {'AAEE': 1},
    {'AAVV': 1},
    {'AAVV': 1},
    {'AACC': 1},
    {'AACC': 1, 'AAVV': 2, 'ADMC': 1},
    {'DAVE': 1},
    {'DDGG': 2, 'AAGG': 1},
    {'AAGG': 3},
    {'AAEE': 2, 'AAVV': 2},
    {'AAHH': 1},
    {'AAVV': 3, 'AACC': 1},
    {'AAEE': 1, 'AAVV': 1},
    {'AAVV': 1},
    {'AAGG': 2, 'AAEE': 2},
    {'AAVV': 2, 'ADEG': 1},
    {'AAVV': 1},
    {'AAVV': 5, 'AACC': 1},
    {'AAGG': 2},
    {'AAVV': 1, 'AAEE': 2},
    {'DAVE': 1, 'AAVV': 1},
    {'AAVV': 1, 'AAMM': 1},
    {'AAHH': 1, 'AAEE': 2},
    {'AAEE': 4},
    {'AAEE': 1},
    {'AAVV': 1, 'AAEE': 4},
    {'AAVV': 1},
    {'AAVV': 2, 'AAEE': 2},
    {'AAVV': 1, 'AAMM': 1},
    {'AAVV': 5},
    {'AAHH': 2},
    {'AAEE': 1},
    {'AAVV': 4},
    {'AAVV': 2, 'AAMM': 1, 'AAEE': 2},
    {'AAVV': 3, 'AAEE': 2},
    {'AAVV': 3},
    {'AAVV': 1},
    {'AAEE': 2},
    {'AAVV': 3, 'AAEE': 1},
    {'AAVV': 2},
    {'AAVV': 1},
    {'AAVV': 3},
    {'AAEE': 2},
    {'AAGG': 3},
    {'AAVV': 1},
    {'AAVV': 2, 'AAEE': 2},
    {'AAEE': 5, 'AAVV': 2},
    {'AAEE': 1, 'AAGG': 2},
    {'AAEE': 1},
    {'AAVV': 1},
    {'AAVV': 4},
    {'AAVV': 2},
    {'AAEE': 1},
    {'ADCV': 4, 'AAVV': 2},
    {'AAVV': 4, 'AAEE': 3},
    {'AAEE': 3, 'AAGG': 1},
    {'AAVV': 2},
    {'AAVV': 1},
    {'AAVV': 2},
    {'AAVV': 2, 'AAGG': 1},
    {'AAVV': 1, 'AAEE': 1},
    {'AAVV': 6, 'AAEE': 2},
    {'AACC': 3, 'AAVV': 1},
    {'AAEE': 1},
    {'AACC': 1},
    {'AAMM': 1, 'AAEE': 4, 'AAVV': 1},
    {'AAUU': 1},
    {'AAVV': 4},
    {'AAEE': 1, 'AAVV': 1},
    {'AAVV': 1},
    {'AAEE': 2},
    {'AAVV': 2, 'AAEE': 2},
    {'AAVV': 5, 'AAHH': 2, 'AAEE': 2},
]

DESCRIPTIVE = {
    '0': [
    ['Concept', 'Question', 'Credit example'],
    ['Constraint locus', 'Where is the limiting condition classified?', 'Meso level, access to human and financial capital'],
    ['Empirical manifestation', 'Which barrier appears in the account?', 'Banking and early credit'],
    ['Actor incidence', 'Whose immediate activity is restricted?', 'A firm financing trade, a founder qualifying personally or a customer obtaining a lease'],
],
    '1': [
    ['Level', 'Category', 'Evidence sought and boundary'],
    ['Micro', 'Intellectual (MI)', 'Gaps in knowledge, judgment or skill. Weak demand alone cannot establish inadequate testing.'],
    ['Micro', 'Cultural (MC)', 'Internalized duty or conflict over legitimate roles. Separate personal obligation from an external sanction.'],
    ['Meso', 'Human and financial capital (HC)', 'Restricted access to staff, skills, cash, credit or investment. Identify who needs the resource.'],
    ['Meso', 'Social capital (SC)', 'Restricted access to contacts, intermediaries or trust. A funding shortfall alone does not identify a missing relationship.'],
    ['Macro', 'Informal norms (NO)', 'External expectations, bias or social sanctions. Distinguish personal treatment from a claim about a group.'],
    ['Macro', 'Formal institutions (FI)', 'An external rule, permit or standard limits an activity. A voluntary internal policy alone is insufficient.'],
    ['Macro', 'Market distortions (MD)', 'Restricted participation or choice of trading partner. The account records perceived limits on choice, without independently establishing market failure.'],
],
    '4': [
    ['Source', 'Role', 'Activity and reported restriction'],
    ['S009 P0089', 'Venture', 'The firm had limited options for financing trade through banks.'],
    ['S112 P0035', 'Venture', 'The guest linked access to bank support to the stage reached by the business.'],
    ['S084 P0045', 'Entrepreneur', 'Uncertainty about continued residence affected personal eligibility.'],
    ['S028 P0041', 'Customer', 'A prospective lessee could face refusal or an unaffordable rate.'],
    ['S006 P0014', 'Customer', 'New entrepreneurs struggled to obtain credit from traditional banks.'],
    ['S090 P0046', 'Group', 'Firms with intangible products struggled to secure debt financing.'],
    ['S140 15:08', 'Customer', 'The guest described higher rates or refusal for borrowers with a limited credit record.'],
],
    '11': [
    ['Assignment and source', 'Activity', 'Attribution limit'],
    ['IF081 · S053 P0073', 'Hiring ahead of demand created fixed costs.', 'The account does not identify a sole decision maker.'],
    ['IF087 · S060 P0047', 'The team expected immediate adoption of an app.', 'A collective forecast may have several sources.'],
    ['IF088 · S060 P0051', 'The speaker recalled disregarding feedback.', 'The account moves between personal reflection and team conduct.'],
    ['IF143 · S104 P0073', 'The team sought a clearer reason for customers to use its platform.', 'An open product question is weak evidence of a past error.'],
    ['IF153 · S110 P0037', 'Commercial interest fell short of expectations.', 'The costs of preclinical work offer another explanation.'],
    ['IF170 · S123 P0041', 'The team reconsidered buyers’ needs for tissue models.', 'The mismatch was prospective.'],
    ['IF171 · S123 P0041', 'The speaker described an overly simple first round of customer testing.', 'The procedure is clearer than any one person’s responsibility.'],
],
    '12': [
    ['Category', 'Search terms and variants'],
    ['MI', 'know how, skill(s), knowledge, expertise, test, testing, understand'],
    ['MC', 'family, children, kids, guilt, parenting, childcare'],
    ['HC', 'capital, cash, money, funding, financ prefix, hire, hiring, talent, staff, loan, credit, investor(s)'],
    ['SC', 'trust, network, connection(s), credibility, contact(s), introduction(s)'],
    ['NO', 'discrimination, bias, stereotype(s), racism, sexism, gender, prejudice'],
    ['FI', 'regulat prefix, law(s), legal, licenc or licens prefix, permit(s), compliance, visa(s), rule(s), polic followed by y or ies'],
    ['MD', 'monopol prefix, only buyer, only purchaser, only one buyer, only one purchaser, price fixing, market power'],
],
    '16': [
    ['Assignment', 'Proposed', 'Final', 'Reason'],
    ['IF007 · S009', 'Shared', 'Customer', 'The permit applies to the developer. The supplier waits for its client.'],
    ['IF009 · S010\nIF051 · S042', 'Founder', 'Venture', 'Outreach and referrals concern business development.'],
    ['IF010, IF011 · S011\nIF034 · S022', 'Founder', 'Community', 'The accounts concern collective expectations, recognition and investor questioning.'],
    ['IF149 to IF152\nS110', 'Customer', 'Venture', 'Requirements shape the venture’s choice to supply inputs instead of manufacturing finished tests.'],
],
    '18': [
    ['Assignment', 'Decision', 'Reason or revised interpretation'],
    ['IF033 · S022', 'MD2 to FI3', 'Health requirements restricted production by prospective kitchen users. The role changed from venture to customer.'],
    ['IF048 · S030', 'FI1 to FI3', 'Known deposit eligibility rules governed processing. The guest understood the rules.'],
    ['IF061 · S045', 'Exclude SC3', 'No distinct trust restriction beyond the bias and recognition evidence.'],
    ['IF084 · S059', 'Exclude MI3', 'Employee experience without a clear founder role.'],
    ['IF094 · S063', 'Retain FI3', 'Procurement checks shaped outsourcing and data access. The passage did not establish a legal backup duty.'],
    ['IF104 · S067', 'Exclude SC2', 'Hypothetical network barrier.'],
    ['IF135 · S084', 'Retain SC3', 'Support for the trust interpretation was indirect. Direct network evidence retained the direct rating for social capital.'],
    ['IF190 · S132', 'NO7 to NO5', 'The replacement passage concerns employment barriers facing an Indigenous community. The prior passage concerned personal childhood experience.'],
    ['IF198 · S136', 'Exclude MI3', 'Learning alone does not establish a knowledge restriction.'],
    ['IF205 · S138', 'Exclude SC3', 'Trust building without demonstrated restriction.'],
    ['IF211 · S143', 'Exclude HC3', 'Unpaid work alone does not establish income pressure.'],
],
    '23': [
    ['Source', 'Code', 'Role', 'Restricted activity'],
    ['S011 P0079', 'MC3', 'Community', 'Combining childcare with running a business'],
    ['S014 P0097', 'MI1', 'Customer', 'Identifying the target market'],
    ['S022 P0064', 'HC3', 'Community', 'Meeting loan payments'],
    ['S022 P0076', 'HC6', 'Customer', 'Affording a commercial kitchen'],
    ['S042 P0154', 'MI3', 'Customer', 'Interpreting labels to select wine'],
    ['S044 P0061', 'MI3', 'Customer', 'Handling a difficult employee conversation'],
    ['S060 P0163', 'NO5', 'Community', 'Entering the local labour market'],
    ['S067 P0070', 'HC4', 'Customer', 'Recruiting against large technology firms'],
    ['S086 P0043', 'MI3', 'Community', 'Acquiring practical business expertise'],
    ['S087 P0064', 'HC1', 'Community', 'Financing early commercialization'],
    ['S087 P0076', 'FI5', 'Community', 'Entering a market under insurance rules'],
    ['S108 P0034', 'HC4', 'Customer', 'Reaching international student candidates'],
    ['S137 L0184', 'SC3', 'Venture', 'Winning trust for a new infant-care product'],
    ['S140 L0166', 'HC2', 'Customer', 'Obtaining affordable credit'],
],
}

HEADINGS = [
    ['Concept', 'Question', 'Credit example'],
    ['Level', 'Category', 'Evidence sought and boundary'],
    ['Unit', 'Proposed', 'Initial review', 'Final'],
    ['Level', 'Venture', 'Founder', 'Group', 'Client', 'Household', 'Other', 'Total'],
    ['Source', 'Role', 'Activity and reported restriction'],
    ['Information used', 'Full sample', 'Interview held out', 'Held-out match rate'],
    ['Role', 'Base', 'Overall', 'Level', 'Category', 'Pattern'],
    ['Reviewer A by B', 'Approve', 'Disapprove', 'Insufficient', 'Total'],
    ['Measure', 'Estimate', 'Lower', 'Upper'],
    ['Rule', 'Eligible patterns', 'More than one role', 'Share (%)'],
    ['Result after deletion', 'All assignments establish eligibility', 'Only single roles establish eligibility'],
    ['Assignment and source', 'Activity', 'Attribution limit'],
    ['Category', 'Search terms and variants'],
    ['Specification', 'Assignments', 'Overall', 'Level', 'Category', 'Pattern'],
    ['Reviewer A by B', 'Approve', 'Disapprove', 'Total'],
    ['Measure', 'Estimate', 'Lower', 'Upper', 'Valid draws'],
    ['Assignment', 'Proposed', 'Final', 'Reason'],
    ['Recorded gender (109 guest IDs)', 'n', '%'],
    ['Assignment', 'Decision', 'Reason or revised interpretation'],
    ['Estimation and scoring set', 'N', 'Overall', 'Level', 'Category', 'Pattern'],
    ['Code', 'N', 'Roles', 'Cue in definition', 'Evidence needed'],
    ['Sample', 'Weighting', 'Overall', 'Level', 'Category', 'Pattern'],
    ['Pattern group', 'Cases', 'Category', 'Pattern', 'Gap'],
    ['Source', 'Code', 'Role', 'Restricted activity'],
    ['Category', 'n', 'Share', 'Episode', 'Guest-linked'],
    ['A vs B', 'A only', 'B only', 'Gap (pp)', 'Raw p', 'Holm p', 'Selections'],
]

CUES = {
    'MI': [
    'Personal knowledge or judgment',
    'Check whether a founder, team or user lacked the relevant knowledge.',
],
    'MC': [
    'Internalized duty or conflict',
    'Distinguish personal obligation from a shortfall in shared necessities.',
],
    'HC': [
    'Applicant or employer implied in some patterns',
    'Identify the borrower, payer or party responsible for hiring.',
],
    'SC': [
    'Relationship needed for access',
    'Determine who needs the introduction or must establish credibility.',
],
    'NO': [
    'Identity or conduct subject to sanction',
    'Distinguish a personal encounter from a claim about a group.',
],
    'FI': [
    'Party subject to a rule',
    'Check whether a provider must comply or a user must qualify.',
],
    'MD': [
    'Trading position or market access',
    'Identify the excluded participant. Four observations limit comparison.',
],
}

CAPTIONS = [
    'Table 1. From a reported barrier to a claim about an actor',
    'Table 2. Operational boundaries for the seven categories',
    'Table 3. From initial proposals to the analysis after coverage review',
    'Table 4. Affected roles by theoretical level, counted across 232 assignments',
    'Table 5. Banking and early credit across seven interviews',
    'Table 6. Match with recorded single-role attributions across 228 assignments',
    'Table 7. Recovery of each affected role in held-out interviews',
    'Table S1. Reviewer judgments before adjudication',
    'Table S2. Agreement measures and 95% episode bootstrap intervals',
    'Table S3. Sensitivity of observed actor diversity to the inclusion rule',
    'Table S3a. Actor diversity after deleting one interview at a time',
    'Table S4. Seven venture attributions within intellectual constraints',
    'Table S4a. Category terms used in the lexical screen',
    'Table S5. Number of matches under alternative specifications',
    'Table S6. Decision cross-classification for actor proposals',
    'Table S7. Agreement in the second round, with 95% bootstrap intervals',
    'Table S8. Role changes confirmed by the third reviewer',
    'Table S9. Guest gender and industry representation in the Canadian sample',
    'Table S10. Decisions following the contextual audit of 224 assignments',
    'Table S11. Sensitivity to the supplementary retrieval stage',
    'Table S12. Role cues in the seven definitions',
    'Table S13. Match rates under different weighting choices (%)',
    'Table S14. Paired matches by status of the leading role in the pattern group',
    'Table S15. Fourteen retained additions to the 218-assignment inventory',
    'Table S16. Interview shares and 95% bootstrap intervals (%)',
    'Table S17. Exact two-sided McNemar tests with Holm adjustment',
]

FIGURE_CAPTIONS = [
    'Figure 1. Distinguishing constraint locus from actor incidence',
    'Figure 2. Episode shares and 95% episode bootstrap intervals',
    'Figure 3. Overlap of micro, meso and macro constraints',
    'Figure 4. Affected roles within each constraint category',
    'Figure 5. Role diversity across the 29 recurring empirical patterns',
    'Figure S1. Assignment counts and distinct interviews per attribution',
    'Figure S2. Distribution of roles across all 40 empirical patterns',
    'Figure S3. Full-sample and held-out match rates across 228 single-role assignments',
    'Figure S4. Recovery of each recorded role across 83 held-out interviews',
]

if __name__ == "__main__":
    main()
