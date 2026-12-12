# Признаки, обучение и прогноз лучшего ансамбля.
from pathlib import Path

from functools import lru_cache

import gc

import json

import re

import time

import numpy as np

import pandas as pd

import scipy.sparse as sp

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.feature_extraction import FeatureHasher

from sklearn.linear_model import LogisticRegression

from threadpoolctl import threadpool_limits

SEED = 2026

THREADS = 5

import os

ROOT = Path(__file__).resolve().parent

DATA = Path(os.environ.get('AVITO_DATA', ROOT/'data')).resolve()

CACHE = ROOT/'work/component_b'

CACHE.mkdir(parents=True, exist_ok=True)

NUMERIC = ['pctr', 'price', 'item_age_days', 'category', 'location_id',
           'user_known', 'user_history_present', 'user_views_7d',
           'user_item_views_7d', 'user_logcat_views_7d', 'user_item_hours_since_view',
           'user_logcat_view_share_7d', 'user_logcat_hours_since_view',
           'user_logcat_median_view_price_7d', 'price_vs_user_logcat_median_7d']

TOKEN = re.compile(r'[a-zа-я0-9]+')

def log(*args):
    print(time.strftime('%H:%M:%S'), *args, flush=True)

def read_raw(data=DATA, cache=CACHE):
    saved = cache / 'raw.pkl'
    if saved.exists():
        return pd.read_pickle(saved)
    frames = []
    dtype = {c: 'float32' for c in NUMERIC}
    dtype.update(item_age_days='float64', day='int8')
    for split in ['train', 'test']:
        d = pd.read_csv(data / f'{split}.csv.gz', dtype=dtype,
                        keep_default_na=False, na_values={c: [''] for c in NUMERIC})
        if split == 'test':
            d['target'] = np.int8(-1)
        d['target'] = d.target.astype('int8')
        d['is_test'] = np.int8(split == 'test')
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    del frames
    for c in ['search_id', 'item_id', 'query', 'title']:
        d[c] = d[c].fillna('').astype('category')
    d['row_id'] = np.arange(len(d), dtype=np.int32)
    assert not d[['search_id', 'item_id']].duplicated().any()
    assert set(d.loc[d.is_test == 0, 'target'].unique()) <= {0, 1, 3}
    d.to_pickle(saved)
    meta = d[['search_id', 'item_id', 'day', 'target', 'pctr', 'is_test', 'row_id']].copy()
    for c in ['search_id', 'item_id']:
        meta[c] = meta[c].astype(str)
    meta.to_parquet(cache / 'meta.parquet', index=False)
    log('raw', d.shape, 'memory MB', round(d.memory_usage(deep=True).sum() / 1e6))
    return d

def norm(s):
    return s.lower().replace('ё', 'е')

def stem(t):
    return t[:5] if len(t) > 5 and not t.isdigit() else t

def stem_text(s):
    return ' '.join(stem(t) for t in TOKEN.findall(norm(s)))

@lru_cache(maxsize=40000)
def parts(s):
    normalized = norm(s)
    tokens = TOKEN.findall(normalized)
    tok = frozenset(tokens)
    stems = frozenset(stem(t) for t in tokens)
    tri = frozenset(normalized[i:i+3] for i in range(max(0, len(normalized)-2)))
    digits = frozenset(t for t in tok if any(c.isdigit() for c in t))
    return normalized, tokens, tok, stems, tri, digits

def lexical_features(d):
    cols = ['query_chars', 'title_chars', 'query_tokens', 'title_tokens', 'token_overlap',
            'query_token_coverage', 'token_jaccard', 'prefix_coverage', 'stem_precision',
            'stem_jaccard', 'char3_coverage', 'char3_dice', 'query_in_title',
            'query_digit_coverage', 'extra_title_digits', 'title_hidden', 'query_empty',
            'title_empty', 'title_query_len_ratio', 'q_first_in_t', 'same_first_token',
            'prefix4_coverage', 'title_upper_frac', 'title_latin_frac', 'title_has_digit',
            'title_new', 'title_used']
    out = np.empty((len(d), len(cols)), dtype=np.float32)
    for i, (q, title) in enumerate(zip(d['query'], d.title)):
        qs, ql, qt, qp, qg, qd = parts(q)
        ts, tl, tt, tp, tg, td = parts(title)
        ov, cm = len(qt & tt), len(qg & tg)
        out[i] = [len(qs), len(ts), len(ql), len(tl), ov,
                  ov/max(len(qt), 1), ov/max(len(qt|tt), 1), len(qp&tp)/max(len(qp), 1),
                  len(qp&tp)/max(len(tp), 1), len(qp&tp)/max(len(qp|tp), 1),
                  cm/max(len(qg), 1), 2*cm/max(len(qg)+len(tg), 1), bool(qs and qs in ts),
                  len(qd&tt)/max(len(qd), 1) if qd else -1, len(td-qd), '[скрыто]' in ts,
                  not qt, not tt, len(ts)/max(len(qs), 1), bool(ql and stem(ql[0]) in tp),
                  bool(ql and tl and stem(ql[0]) == stem(tl[0])),
                  len({t[:4] for t in qt}&{t[:4] for t in tt})/max(len(qt), 1),
                  sum(c.isupper() for c in title)/max(len(title), 1),
                  sum(c.isascii() and c.isalpha() for c in title)/max(len(title), 1),
                  bool(td), bool(re.search(r'\bнов(?:ый|ая|ое|ые)\b|\bnew\b', ts)),
                  bool(re.search(r'б/у|\bбу\b', ts))]
        if i and i % 750000 == 0:
            log('lexical', i)
    parts.cache_clear()
    return pd.DataFrame(out, columns=cols)

def base_features(d, cache=CACHE):
    dest = cache / 'base.parquet'
    if dest.exists():
        log('base features cached')
        return
    text = lexical_features(d)
    train_past = d.loc[(d.is_test == 0) & (d.day <= 2)]
    titles = train_past.title.drop_duplicates()
    if len(titles) > 250000:
        titles = titles.sample(250000, random_state=SEED)
    corpus = pd.concat([train_past['query'].drop_duplicates().astype(str), titles.astype(str)])
    for name, vec in [
        ('cos_char3', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 3), min_df=3,
                                    max_features=120000, sublinear_tf=True,
                                    preprocessor=norm, dtype=np.float32)),
        ('cos_word', TfidfVectorizer(token_pattern=r'[a-zа-я0-9]+', min_df=2,
                                   max_features=160000, sublinear_tf=True,
                                   preprocessor=stem_text, dtype=np.float32))]:
        vec.fit(corpus)
        sim = np.empty(len(d), dtype=np.float32)
        for start in range(0, len(d), 20000):
            end = min(start+20000, len(d))
            q = vec.transform(d['query'].iloc[start:end])
            t = vec.transform(d.title.iloc[start:end])
            sim[start:end] = np.asarray(q.multiply(t).sum(1)).ravel()
        text[name] = sim
        log(name, 'vocabulary', len(vec.vocabulary_))
    del corpus, train_past, titles, vec, q, t
    x = d[NUMERIC].astype(np.float32).copy()
    for c in ['price', 'item_age_days', 'user_views_7d', 'user_item_views_7d',
              'user_logcat_views_7d', 'user_item_hours_since_view',
              'user_logcat_hours_since_view', 'user_logcat_median_view_price_7d']:
        x['log1p_'+c] = np.log1p(d[c].clip(lower=0)).astype(np.float32)
    p = d.pctr.clip(1e-5, 1-1e-5)
    x['pctr_logit'] = np.log(p/(1-p)).astype(np.float32)
    x['pctr_zero'] = d.pctr.eq(0).astype(np.float32)
    x['price_zero'] = d.price.le(1).astype(np.float32)
    x['has_previous_item_view'] = d.user_item_views_7d.gt(0).astype(np.float32)
    x = pd.concat([x, text], axis=1)
    g = x.groupby(d.search_id, observed=True, sort=False)
    x['query_size'] = g.pctr.transform('size').astype(np.float32)
    for c in ['pctr', 'pctr_logit', 'log1p_price', 'log1p_item_age_days',
              'user_item_views_7d', 'cos_char3', 'cos_word', 'query_token_coverage',
              'prefix_coverage', 'char3_dice', 'title_chars']:
        h = g[c]
        mean = h.transform('mean')
        x[c+'_rank'] = h.rank(method='average', pct=True).astype(np.float32)
        x[c+'_dm'] = (x[c]-mean).astype(np.float32)
        x[c+'_dmax'] = (x[c]-h.transform('max')).astype(np.float32)
        if c in ['pctr', 'pctr_logit', 'log1p_price', 'log1p_item_age_days']:
            x[c+'_z'] = ((x[c]-mean)/(h.transform('std')+1e-6)).astype(np.float32)
            x[c+'_dmedian'] = (x[c]-h.transform('median')).astype(np.float32)
    x['pctr_ratio_max'] = (d.pctr/(g.pctr.transform('max')+1e-9)).astype(np.float32)
    x['pctr_search_mean'] = g.pctr.transform('mean').astype(np.float32)
    x['pctr_search_std'] = g.pctr.transform('std').astype(np.float32)
    x['price_search_std'] = g.log1p_price.transform('std').astype(np.float32)
    x['location_search_share'] = (d.groupby(['search_id', 'location_id'], observed=True)
                                    .row_id.transform('size')/x.query_size).astype(np.float32)
    x['title_dup_in_search'] = d.groupby(['search_id', 'title'], observed=True).row_id.transform('size').astype(np.float32)
    x['pctr_x_text'] = (x.pctr_z*x.cos_char3_dm).astype(np.float32)
    x.replace([np.inf, -np.inf], np.nan, inplace=True)
    x.to_parquet(dest, index=False)
    log('base saved', x.shape)

def context_features(d, seed=0, cache=CACHE):
    dest = cache / f'context_s{seed}.parquet'
    if dest.exists():
        log('context cached', seed)
        return
    rng = np.random.default_rng(seed)
    n_searches = len(d.search_id.cat.categories)
    assignment = rng.integers(0, 3, n_searches, dtype=np.int8)
    grp = assignment[d.search_id.cat.codes.to_numpy()]
    grp[d.is_test.to_numpy() == 1] = 3
    pd.Series(grp, name='context_group').to_frame().to_parquet(cache/f'groups_s{seed}.parquet', index=False)
    use = d.pctr.gt(0).to_numpy()
    f = d.loc[use, NUMERIC+['day']].reset_index(drop=True)
    f['grp'] = grp[use]
    f['item'] = d.item_id.cat.codes.to_numpy()[use]
    f['qid'] = d['query'].cat.codes.to_numpy()[use]
    f['sid'] = d.search_id.cat.codes.to_numpy()[use]

    for name, keys in [('u1', ['location_id', 'user_views_7d', 'user_known']),
                       ('u2', ['location_id', 'user_views_7d', 'user_known',
                               'user_logcat_views_7d', 'user_logcat_median_view_price_7d',
                               'user_logcat_view_share_7d'])]:
        f[name] = pd.util.hash_pandas_object(f[keys], index=False).to_numpy()
    p = f.pctr.clip(1e-5, 1-1e-5).to_numpy(dtype=np.float64)
    x = np.log(p/(1-p))
    ages = f.item_age_days.to_numpy(dtype=np.float64)*1440
    out = {}

    def store(name, values):
        a = np.full(len(d), np.nan, dtype=np.float32)
        a[use] = np.asarray(values, dtype=np.float32)
        out[name] = a

    def context(keys, pre):
        gid = f.groupby(keys, sort=False, dropna=False, observed=True).ngroup().to_numpy()
        s = pd.Series(x)
        g = s.groupby(gid, sort=False)
        n = g.transform('size').to_numpy()
        other = n-1
        mean = np.where(other > 0, (g.transform('sum').to_numpy()-x)/np.maximum(other, 1), np.nan)
        maximum = g.transform('max').to_numpy()
        minimum = g.transform('min').to_numpy()
        second_max = pd.Series(np.where(x < maximum, x, np.nan)).groupby(gid).transform('max').to_numpy()
        second_min = pd.Series(np.where(x > minimum, x, np.nan)).groupby(gid).transform('min').to_numpy()
        nmax = pd.Series(x == maximum).groupby(gid).transform('sum').to_numpy()
        nmin = pd.Series(x == minimum).groupby(gid).transform('sum').to_numpy()
        omax = np.where((x == maximum)&(nmax == 1), second_max, maximum)
        omin = np.where((x == minimum)&(nmin == 1), second_min, minimum)
        omax[other == 0] = np.nan
        omin[other == 0] = np.nan
        store(pre+'_n', other)
        store(pre+'_dev_mean', x-mean)
        store(pre+'_dev_max', x-omax)
        store(pre+'_dev_min', x-omin)
        store(pre+'_frac_higher', (n-g.rank(method='max').to_numpy())/np.maximum(other, 1))
        if pre == 'sd':
            store('sd_other_mean', mean)
            store('sd_other_mean_dm', mean-pd.Series(mean).groupby(f.sid).transform('mean').to_numpy())
        return gid

    def gaps(gid, pre):
        order = np.lexsort((x, gid))
        gs, xs = gid[order], x[order]
        new = np.r_[True, (gs[1:] != gs[:-1]) | (xs[1:] != xs[:-1])]
        inverse = np.cumsum(new)-1
        ug, ux = gs[new], xs[new]
        after = np.r_[ug[1:] == ug[:-1], False]
        before = np.r_[False, ug[1:] == ug[:-1]]
        up = np.where(after, np.r_[ux[1:], np.nan]-ux, np.nan)
        down = np.where(before, ux-np.r_[np.nan, ux[:-1]], np.nan)
        maximum = pd.Series(up).groupby(ug).transform('max').to_numpy()
        g = pd.Series(ux).groupby(ug)
        n = g.transform('size').to_numpy()
        fs = {'gap_up': up, 'gap_down': down, 'max_gap': maximum,
              'before_max_gap': np.where(np.isnan(up), np.nan, (up >= maximum-1e-12).astype(float)),
              'gap_fraction': up/(maximum+1e-9),
              'position': np.where(n > 1, g.cumcount().to_numpy()/np.maximum(n-1, 1), np.nan),
              'unique_scores': n, 'ties': np.bincount(inverse)-1,
              'span': g.transform('max').to_numpy()-g.transform('min').to_numpy()}
        for name, values in fs.items():
            a = np.empty(len(x));a[order] = values[inverse]
            store(pre+'_'+name, a)

    def sequence(gid, pre):

        block = pd.DataFrame({'g': gid, 'age': ages, 'x': x})
        a = block.groupby(['g', 'age'], sort=True).x.agg(['mean', 'max', 'min', 'size']).reset_index()
        g = a.groupby('g', sort=False)
        a['prev'] = g['mean'].shift(1)
        a['next'] = g['mean'].shift(-1)
        a['prev_age'] = g.age.shift(1)
        a['next_age'] = g.age.shift(-1)
        a['before_max'] = a.groupby('g')['max'].cummax().groupby(a.g).shift(1)
        a['first'] = g['mean'].transform('first')
        a['last'] = g['mean'].transform('last')
        a['position'] = g.cumcount()
        a['n_blocks'] = g['mean'].transform('size')
        a['future_max'] = a.iloc[::-1].groupby('g')['max'].cummax().groupby(a.g.iloc[::-1]).shift(1).iloc[::-1]
        a['future_min'] = a.iloc[::-1].groupby('g')['min'].cummin().groupby(a.g.iloc[::-1]).shift(1).iloc[::-1]
        merged = block[['g', 'age']].merge(a, on=['g', 'age'], how='left', validate='many_to_one', sort=False)
        delta = merged['next'].to_numpy()-x
        store(pre+'_previous_delta', x-merged['prev'].to_numpy())
        store(pre+'_previous_minutes', ages-merged.prev_age.to_numpy())
        store(pre+'_previous_max_delta', x-merged.before_max.to_numpy())
        store(pre+'_next_delta', delta)
        store(pre+'_next_minutes', merged.next_age.to_numpy()-ages)
        store(pre+'_future_max_delta', merged.future_max.to_numpy()-x)
        store(pre+'_future_min_delta', merged.future_min.to_numpy()-x)
        store(pre+'_last_delta', merged['last'].to_numpy()-x)
        store(pre+'_first_delta', x-merged['first'].to_numpy())
        store(pre+'_blocks_after', merged.n_blocks.to_numpy()-merged.position.to_numpy()-1)
        store(pre+'_blocks_before', merged.position.to_numpy())

    groups = [(['grp', 'day', 'item'], 'sd'),
              (['grp', 'day', 'item', 'u1'], 'su1'),
              (['grp', 'day', 'item', 'u2'], 'su2'),
              (['grp', 'day', 'item', 'qid'], 'sq'),
              (['grp', 'item', 'u1'], 'au1'),
              (['grp', 'item', 'u2'], 'au2')]
    for keys, pre in groups:
        gid = context(keys, pre)
        gaps(gid, pre)
        sequence(gid, pre)
        log('context', seed, pre)
        gc.collect()
    result = pd.DataFrame(out).replace([np.inf, -np.inf], np.nan)
    result.to_parquet(dest, index=False)
    log('context saved', seed, result.shape)

def hash_tokens(q, title):
    qt = [stem(x) for x in TOKEN.findall(norm(q))]
    tt = [stem(x) for x in TOKEN.findall(norm(title))]
    out = ['t:'+t for t in tt] + ['b:'+a+'_'+b for a, b in zip(tt, tt[1:])]
    if tt:
        out.append('f:'+tt[0])
    qs, ts = set(qt), set(tt)
    for t in tt:
        out.extend(['m:'+t] if t in qs else ['x:'+a+'|'+t for a in qt[:4]])
    out.extend('miss:'+a for a in qs-ts)
    out.append('len:'+str(min(len(tt), 15)))
    return out

def hashed_text(d, cache=CACHE, bits=19):
    dest = cache/f'hashed_text_{bits}.npz'
    if bits == 19 and (cache/'hashed_text.npz').exists():
        dest = cache/'hashed_text.npz'
    if dest.exists():
        return sp.load_npz(dest)
    hasher = FeatureHasher(n_features=2**bits, input_type='string', alternate_sign=False, dtype=np.float32)
    chunks = []
    for start in range(0, len(d), 150000):
        z = d.iloc[start:start+150000]
        a = hasher.transform(hash_tokens(q, t) for q, t in zip(z['query'], z.title)).tocsr()
        a.data[:] = np.minimum(a.data, 1)
        chunks.append(a)
        log('hash', start)
    a = sp.vstack(chunks, format='csr')
    sp.save_npz(dest, a)
    log('hashed saved', a.shape, a.nnz)
    return a

def text_stack(meta, sparse_x, train_mask, predict_mask, name, cache=CACHE):
    dest = cache/f'bow_{name}.parquet'
    if dest.exists():
        return pd.read_parquet(dest)
    train_ix = np.flatnonzero(train_mask)
    pred_ix = np.flatnonzero(predict_mask)
    assert not np.intersect1d(train_ix, pred_ix).size
    qhash = pd.util.hash_pandas_object(meta.search_id, index=False).to_numpy()
    fold = (qhash % 3).astype(np.int8)
    active = meta.groupby('search_id', sort=False).target.transform('max').to_numpy() > 0
    y = (meta.target.to_numpy() > 0).astype(np.int8)
    weights = np.where(meta.target.to_numpy() == 3, 3., 1.)
    out = np.full(len(meta), np.nan, dtype=np.float32)
    for k in range(3):
        fit = train_mask & (fold != k) & active
        rows = np.flatnonzero(train_mask & (fold == k))
        model = LogisticRegression(C=.08, solver='liblinear', max_iter=100, tol=5e-4, random_state=SEED)
        with threadpool_limits(limits=THREADS):
            model.fit(sparse_x[fit], y[fit], sample_weight=weights[fit])
            out[rows] = model.decision_function(sparse_x[rows]).astype(np.float32)
        log('text inner', name, k, len(rows), int(model.n_iter_[0]))
    model = LogisticRegression(C=.08, solver='liblinear', max_iter=100, tol=5e-4, random_state=SEED)
    fit = train_mask & active
    with threadpool_limits(limits=THREADS):
        model.fit(sparse_x[fit], y[fit], sample_weight=weights[fit])
        for start in range(0, len(pred_ix), 150000):
            rows = pred_ix[start:start+150000]
            out[rows] = model.decision_function(sparse_x[rows]).astype(np.float32)
    result = pd.DataFrame({'bow': out})
    g = result.bow.groupby(meta.search_id, sort=False)
    result['bow_dm'] = (result.bow-g.transform('mean')).astype(np.float32)
    result['bow_rank'] = g.rank(pct=True).astype(np.float32)
    result['bow_dmax'] = (result.bow-g.transform('max')).astype(np.float32)
    result.to_parquet(dest, index=False)
    log('text stack saved', name)
    return result

class NDCG:
    def __init__(self, meta):
        self.q = pd.factorize(meta.search_id, sort=True)[0]
        self.item = pd.factorize(meta.item_id, sort=True)[0]
        self.y = meta.target.to_numpy(dtype=np.float64)
        self.n = int(self.q.max()+1)
        self.ideal = self.dcg(self.y)
        self.active = self.ideal > 0

    def dcg(self, score):
        order = np.lexsort((self.item, -np.asarray(score), self.q))
        q = self.q[order]
        starts = np.r_[0, np.flatnonzero(q[1:] != q[:-1])+1]
        rank = np.arange(len(q))-np.repeat(starts, np.diff(np.r_[starts, len(q)]))
        keep = rank < 10
        return np.bincount(q[keep], weights=self.y[order[keep]]/np.log2(rank[keep]+2), minlength=self.n)

    def per_query(self, score):
        score = np.asarray(score)
        assert np.isfinite(score).all()
        return self.dcg(score)[self.active]/self.ideal[self.active]

    def __call__(self, score):
        return float(self.per_query(score).mean())

def normalized_scores(meta, score):
    p = pd.Series(np.asarray(score))
    g = p.groupby(meta.search_id.to_numpy(), sort=False)
    return ((p-g.transform('mean'))/(g.transform('std').fillna(0)+1e-8)).to_numpy()

def main():
    import sys
    d = read_raw()
    if sys.argv[1] == 'base':
        base_features(d)
    elif sys.argv[1] == 'context':
        context_features(d, int(sys.argv[2]) if len(sys.argv)>2 else 0)
    elif sys.argv[1] == 'bow':
        x = hashed_text(d, bits=int(sys.argv[3]) if len(sys.argv)>3 else 19)
        del d
        gc.collect()
        m = pd.read_parquet(CACHE/'meta.parquet')
        name = sys.argv[2]
        split = name.split('_h')[0]
        if split == 'temporal4':
            fit = (m.is_test == 0)&(m.day <= 2)
            pred = (m.is_test == 0)&(m.day == 4)
        elif split == 'temporal3':
            fit = (m.is_test == 0)&(m.day <= 1)
            pred = (m.is_test == 0)&(m.day == 3)
        elif split == 'full':
            fit, pred = m.is_test == 0, m.is_test == 1
        else:
            k = int(split[-1])
            f = pd.read_parquet(CACHE/'groups_s0.parquet').context_group
            fit = (m.is_test == 0)&((m.day < 4)|((m.day == 4)&(f != k)))
            pred = (m.is_test == 0)&(m.day == 4)&(f == k)
        text_stack(m, x, fit.to_numpy(), pred.to_numpy(), name)


# Обучение второго компонента.
from pathlib import Path

import gc

import json

import sys

import time

import lightgbm as lgb

import numpy as np

import pandas as pd

import pyarrow.parquet as pq

from catboost import CatBoostRanker, Pool

ART = CACHE/'models'

ART.mkdir(exist_ok=True)

def read_into(path, rows, columns, destination):
    offset = 0
    filled = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=65536, columns=columns):
        end = offset+len(batch)
        lo, hi = np.searchsorted(rows, [offset, end])
        if hi > lo:
            a = batch.to_pandas().to_numpy(dtype=np.float32)
            destination[lo:hi] = a[rows[lo:hi]-offset]
            filled += hi-lo
        offset = end
    assert filled == len(rows)

def load_matrix(rows, context_seed=None, bow=None, feature_mode='all'):
    sources = [(CACHE/'base.parquet', None)]
    if context_seed is not None:
        sources.append((CACHE/f'context_s{context_seed}.parquet', None))
    if bow:
        sources.append((CACHE/f'bow_{bow}.parquet', None))
    names = []
    resolved = []
    for path, _ in sources:
        cols = pq.read_schema(path).names
        if feature_mode == 'past' and 'context_' in path.name:
            cols = [c for c in cols if '_previous_' in c or c.endswith('_blocks_before')]
        resolved.append((path, cols))
        names.extend(cols)
    x = np.empty((len(rows), len(names)), dtype=np.float32)
    cursor = 0
    for path, cols in resolved:
        read_into(path, rows, cols, x[:, cursor:cursor+len(cols)])
        cursor += len(cols)
    assert len(set(names)) == len(names)
    return x, names

def group_sizes(meta):
    q = meta.search_id.to_numpy()
    assert pd.Series(q).is_monotonic_increasing
    starts = np.r_[0, np.flatnonzero(q[1:] != q[:-1])+1, len(q)]
    return np.diff(starts).astype(np.int32)

def split_masks(meta, split):
    if split == 'temporal4':
        return ((meta.is_test == 0)&(meta.day <= 2)).to_numpy(), ((meta.is_test == 0)&(meta.day == 4)).to_numpy()
    if split == 'temporal3':
        return ((meta.is_test == 0)&(meta.day <= 1)).to_numpy(), ((meta.is_test == 0)&(meta.day == 3)).to_numpy()
    k = int(split[-1])
    groups = pd.read_parquet(CACHE/'groups_s0.parquet').context_group
    train = (meta.is_test == 0)&((meta.day < 4)|((meta.day == 4)&(groups != k)))
    valid = (meta.is_test == 0)&(meta.day == 4)&(groups == k)
    return train.to_numpy(), valid.to_numpy()

def train(name, split='temporal4', context_seed=None, bow=None, kind='lgb',
          objective='rank_xendcg', rounds=2000, leaves=31, seed=SEED,
          fixed=False, feature_mode='all', full=False, extra_params=None, curve=None):
    started = time.time()
    meta = pd.read_parquet(CACHE/'meta.parquet')
    active = meta.groupby('search_id', sort=False).target.transform('max').to_numpy() > 0
    if full:
        fit, val = (meta.is_test == 0).to_numpy(), (meta.is_test == 1).to_numpy()
    else:
        fit, val = split_masks(meta, split)
    assert not (fit & val).any()
    fit &= active
    ia, iv = np.flatnonzero(fit), np.flatnonzero(val)
    assert meta.iloc[ia].search_id.is_monotonic_increasing
    assert meta.iloc[iv].search_id.is_monotonic_increasing
    a, names = load_matrix(ia, context_seed, bow, feature_mode)
    b, check = load_matrix(iv, context_seed, bow, feature_mode)
    assert names == check
    y = meta.target.to_numpy()
    ma, mb = meta.iloc[ia], meta.iloc[iv]
    ga, gb = group_sizes(ma), group_sizes(mb)
    va = active[iv]
    cats = [names.index(c) for c in ['category', 'location_id']]
    log(name, 'train', a.shape, 'valid', b.shape, 'groups', len(ga), len(gb))
    if kind == 'lgb':

        linear_xe = objective == 'rank_xendcg_linear'
        ylgb = np.where(y == 3, 2, y) if linear_xe else y
        params = dict(objective='rank_xendcg' if linear_xe else objective, metric='ndcg', ndcg_eval_at=[10],
                      label_gain=[0, 1, 2, 3], learning_rate=.035, num_leaves=leaves,
                      min_data_in_leaf=200, feature_fraction=.75, bagging_fraction=.85,
                      bagging_freq=1, lambda_l2=12, max_bin=127, verbosity=-1,
                      num_threads=THREADS, seed=seed, deterministic=True, force_col_wise=True,
                      cat_smooth=30, cat_l2=10, min_data_per_group=150)
        if objective == 'lambdarank':
            params['lambdarank_truncation_level'] = 15
        if linear_xe:
            params['label_gain'] = [0, 1, 3]
        params.update(extra_params or {})
        dtr = lgb.Dataset(a, ylgb[ia], group=ga, categorical_feature=cats, feature_name=names)
        if full or fixed:
            model = lgb.train(params, dtr, rounds)
            best = rounds
        else:
            valmeta = mb.loc[va]
            dva = lgb.Dataset(b[va], ylgb[iv][va], group=group_sizes(valmeta), reference=dtr,
                              categorical_feature=cats, feature_name=names)
            model = lgb.train(params, dtr, rounds, valid_sets=[dva],
                              callbacks=[lgb.early_stopping(130, verbose=False), lgb.log_evaluation(200)])
            best = model.best_iteration
        pred = model.predict(b, num_iteration=best, num_threads=THREADS)
        model.save_model(str(ART/f'{name}.txt'))
        imp = pd.Series(model.feature_importance('gain'), index=names)
    elif kind == 'cat':

        def pool(x, labels=None, group=None):
            z = pd.DataFrame(x, columns=names)
            for c in ['category', 'location_id']:
                z[c] = z[c].fillna(-1).astype('int32')
            return Pool(z, label=labels, group_id=group, cat_features=['category', 'location_id'])
        params = dict(loss_function='YetiRank:mode=NDCG;top=10;dcg_type=Base',
                      eval_metric='NDCG:top=10;type=Base;denominator=LogPosition',
                      depth=6, learning_rate=.06, l2_leaf_reg=10, iterations=rounds,
                      random_seed=seed, thread_count=THREADS, allow_writing_files=False)
        model = CatBoostRanker(**params)
        pt = pool(a, y[ia], ma.search_id)
        if full or fixed:
            model.fit(pt, verbose=200)
            best = rounds
        else:
            pv = pool(b[va], y[iv][va], mb.loc[va, 'search_id'])
            model.fit(pt, eval_set=pv, early_stopping_rounds=100, verbose=200)
            best = model.best_iteration_+1
        pred = model.predict(pool(b), thread_count=THREADS)
        model.save_model(str(ART/f'{name}.cbm'))
        imp = pd.Series(model.get_feature_importance(pt), index=names)
    else:
        raise ValueError(kind)
    assert np.isfinite(pred).all()
    np.save(CACHE/f'pred_{name}.npy', pred)
    np.save(CACHE/f'rows_{name}.npy', iv)
    imp.sort_values(ascending=False).to_csv(ART/f'{name}_importance.csv')
    result = dict(name=name, split=split, context_seed=context_seed, bow=bow, kind=kind,
                  objective=objective, iterations=int(best), features=names, leaves=leaves,
                  seed=seed, fixed=fixed, full=full, feature_mode=feature_mode,
                  train_rows=int(len(ia)), prediction_rows=int(len(iv)), seconds=time.time()-started)
    if not full:
        metric = NDCG(mb)
        result['ndcg10'] = metric(pred)
        result['pctr_ndcg10'] = metric(mb.pctr.to_numpy())
        if curve:
            result['curve'] = {}
            for n in curve:
                z = model.predict(b, num_iteration=n, num_threads=THREADS)
                np.save(CACHE/f'pred_{name}_i{n}.npy',z)
                result['curve'][str(n)] = metric(z)
    result['extra_params'] = extra_params
    (ART/f'{name}.json').write_text(json.dumps(result, indent=2))
    log('RESULT', {k:v for k,v in result.items() if k != 'features'})
    return result


def component_a_load():
    # Загрузка исходных данных
    import pandas as pd, time
    t=time.time()
    dt={"search_id":"string","item_id":"string","query":"string","title":"string"}
    tr=pd.read_csv("data/train.csv.gz", dtype=dt, keep_default_na=False, na_values={c:[""] for c in ["pctr","price","item_age_days","user_item_hours_since_view","user_logcat_view_share_7d","user_logcat_hours_since_view","user_logcat_median_view_price_7d","price_vs_user_logcat_median_7d","user_views_7d","user_item_views_7d","user_logcat_views_7d","location_id","category","user_known","user_history_present"]})
    te=pd.read_csv("data/test.csv.gz", dtype=dt, keep_default_na=False, na_values={c:[""] for c in ["pctr","price","item_age_days","user_item_hours_since_view","user_logcat_view_share_7d","user_logcat_hours_since_view","user_logcat_median_view_price_7d","price_vs_user_logcat_median_7d","user_views_7d","user_item_views_7d","user_logcat_views_7d","location_id","category","user_known","user_history_present"]})
    print(time.time()-t)
    tr.to_parquet("work/component_a/train.parquet"); te.to_parquet("work/component_a/test.parquet")
    print(tr.shape, te.shape); print(tr.dtypes)


def component_a_features():
    # Числовые и текстовые признаки
    import re
    import time

    import numpy as np
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer

    t0 = time.time()
    tr = pd.read_parquet("work/component_a/train.parquet")
    te = pd.read_parquet("work/component_a/test.parquet")
    tr["is_test"] = 0
    te["is_test"] = 1
    te["target"] = -1
    df = pd.concat([tr, te], ignore_index=True)
    df["row_id"] = np.arange(len(df))
    print("loaded", time.time() - t0)


    TOK = re.compile(r"[a-zа-я0-9]+")


    def norm(s):
        return s.lower().replace("ё", "е")


    def toks(s):
        return TOK.findall(norm(s))


    def stem(t):
        return t[:5] if (len(t) > 5 and not t.isdigit()) else t


    pairs = df[["query", "title"]].drop_duplicates().reset_index(drop=True)
    print("unique pairs", len(pairs))
    qs = pairs["query"].fillna("").tolist()
    ts = pairs["title"].fillna("").tolist()
    qcache, tcache = {}, {}
    out = np.zeros((len(pairs), 12), dtype=np.float32)
    for i, (q, t) in enumerate(zip(qs, ts)):
        qt = qcache.get(q)
        if qt is None:
            qt = toks(q)
            qcache[q] = qt
        tt = tcache.get(t)
        if tt is None:
            tt = toks(t)
            tcache[t] = tt
        qset, tset = set(qt), set(tt)
        qst, tst = {stem(x) for x in qt}, {stem(x) for x in tt}
        tst4 = {x[:4] for x in tt}
        m_ex = len(qset & tset)
        m_st = len(qst & tst)
        m_4 = sum(1 for x in qt if x[:4] in tst4)
        qd = {x for x in qt if any(c.isdigit() for c in x)}
        out[i, 0] = len(qt)
        out[i, 1] = len(tt)
        out[i, 2] = m_ex
        out[i, 3] = m_st
        out[i, 4] = m_ex / max(len(qset), 1)
        out[i, 5] = m_st / max(len(qst), 1)
        out[i, 6] = m_st / max(len(tst), 1)
        out[i, 7] = m_st / max(len(qst | tst), 1)
        out[i, 8] = float(len(qt) > 0 and stem(qt[0]) in tst)
        out[i, 9] = float(len(tt) > 0 and len(qt) > 0 and stem(tt[0]) == stem(qt[0]))
        out[i, 10] = (len(qd & tset) / len(qd)) if qd else -1
        out[i, 11] = m_4 / max(len(qt), 1)
    tcols = ["q_ntok", "t_ntok", "m_exact", "m_stem", "frac_q_exact", "frac_q_stem", "frac_t_stem",
             "jacc_stem", "q_first_in_t", "t_first_eq_q_first", "num_match", "frac_q_pref4"]
    for j, c in enumerate(tcols):
        pairs[c] = out[:, j]
    print("token feats", time.time() - t0)


    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), min_df=3, sublinear_tf=True, dtype=np.float32)
    vec.fit(pd.concat([pairs["query"], pairs["title"].drop_duplicates()]).map(norm))
    Q = vec.transform(pairs["query"].map(norm))
    T = vec.transform(pairs["title"].map(norm))
    pairs["cos_char3"] = np.asarray(Q.multiply(T).sum(1)).ravel()
    vecw = TfidfVectorizer(analyzer="word", token_pattern=r"[a-zа-я0-9]+", min_df=2, sublinear_tf=True,
                           preprocessor=lambda s: " ".join(stem(x) for x in toks(s)), dtype=np.float32)
    vecw.fit(pd.concat([pairs["query"], pairs["title"].drop_duplicates()]))
    Q = vecw.transform(pairs["query"])
    T = vecw.transform(pairs["title"])
    pairs["cos_word"] = np.asarray(Q.multiply(T).sum(1)).ravel()
    print("tfidf", time.time() - t0)

    df = df.merge(pairs, on=["query", "title"], how="left")
    df = df.sort_values("row_id").reset_index(drop=True)

    title = df["title"].fillna("")
    df["t_len"] = title.str.len()
    df["t_hidden"] = title.str.contains(r"\[скрыто\]", regex=True).astype(np.int8)
    df["t_has_digit"] = title.str.contains(r"\d", regex=True).astype(np.int8)
    df["t_upper_frac"] = title.str.count(r"[A-ZА-ЯЁ]") / df["t_len"].clip(lower=1)
    df["t_latin_frac"] = title.str.count(r"[A-Za-z]") / df["t_len"].clip(lower=1)
    tl = title.str.lower()
    df["t_new"] = tl.str.contains(r"\bнов(?:ый|ая|ое|ые|ая)\b|\bnew\b", regex=True).astype(np.int8)
    df["t_used"] = tl.str.contains(r"\bб/у\b|\bбу\b", regex=True).astype(np.int8)
    df["q_len"] = df["query"].fillna("").str.len()
    df["q_latin"] = df["query"].fillna("").str.contains(r"[A-Za-z]", regex=True).astype(np.int8)


    df["log_price"] = np.log1p(df["price"].clip(lower=0))
    df["price_zero"] = (df["price"] <= 1).astype(np.int8)
    df["log_age"] = np.log1p(df["item_age_days"].clip(lower=0))
    df["uiv_pos"] = (df["user_item_views_7d"] > 0).astype(np.int8)

    g = df.groupby("search_id", sort=False)
    df["s_n"] = g["item_id"].transform("size")


    def rel(col, asc=False, name=None):
        name = name or col
        gc = g[col]
        df[f"{name}_rk"] = gc.rank(method="average", ascending=asc, pct=True)
        mean = gc.transform("mean")
        std = gc.transform("std")
        df[f"{name}_dm"] = df[col] - mean
        df[f"{name}_z"] = (df[col] - mean) / (std + 1e-6)
        df[f"{name}_dmax"] = df[col] - gc.transform("max")
        df[f"{name}_dmed"] = df[col] - gc.transform("median")


    df["log_pctr"] = np.log(df["pctr"].clip(lower=1e-5))
    df["logit_pctr"] = np.log(df["pctr"].clip(1e-5, 1 - 1e-5) / (1 - df["pctr"].clip(1e-5, 1 - 1e-5)))
    rel("pctr")
    rel("logit_pctr")
    df["pctr_ratio_max"] = df["pctr"] / (g["pctr"].transform("max") + 1e-9)
    df["pctr_s_mean"] = g["pctr"].transform("mean")
    df["pctr_s_std"] = g["pctr"].transform("std")
    df["pctr_rank_int"] = g["pctr"].rank(method="first", ascending=False)
    rel("log_price")
    df["lp_s_mean"] = g["log_price"].transform("mean")
    df["lp_s_std"] = g["log_price"].transform("std")
    rel("log_age")
    df["age_s_med"] = g["log_age"].transform("median")
    for c in ["cos_char3", "cos_word", "frac_q_stem", "m_stem", "jacc_stem", "frac_q_pref4"]:
        gc = g[c]
        df[f"{c}_dmax"] = df[c] - gc.transform("max")
        df[f"{c}_dm"] = df[c] - gc.transform("mean")
        df[f"{c}_rk"] = gc.rank(method="average", ascending=False, pct=True)
    df["t_len_dm"] = df["t_len"] - g["t_len"].transform("mean")
    df["pvu_dm"] = df["price_vs_user_logcat_median_7d"] - g["price_vs_user_logcat_median_7d"].transform("mean")
    df["uiv_s_sum"] = g["uiv_pos"].transform("sum")
    df["title_dup_in_s"] = df.groupby(["search_id", "title"], sort=False)["item_id"].transform("size")

    df["pctr_x_cos"] = df["pctr_z"] * df["cos_char3_dm"]


    n_s_day = df.groupby(["is_test", "day"])["search_id"].transform("nunique")
    icd = df.groupby(["is_test", "day", "item_id"])["search_id"].transform("size")
    df["item_freq_day"] = icd / n_s_day
    df["item_freq_day_rk"] = df.groupby("search_id")["item_freq_day"].rank(pct=True)
    iq = df.groupby(["is_test", "item_id"])["query"].transform("nunique")
    df["item_nq"] = iq

    df["category_c"] = df["category"].astype("int32")
    print("done", time.time() - t0, df.shape)
    df.drop(columns=["query", "title"]).to_parquet("work/component_a/feats.parquet")


def component_a_text():
    # Текстовая модель с разбиением по дням
    import re
    import sys
    import time

    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    from sklearn.feature_extraction import FeatureHasher
    from sklearn.linear_model import LogisticRegression

    t0 = time.time()
    cols = ["search_id", "item_id", "day", "query", "title", "target"]
    tr = pd.read_parquet("work/component_a/train.parquet", columns=cols)
    te = pd.read_parquet("work/component_a/test.parquet", columns=cols[:-1])
    tr["is_test"] = 0
    te["is_test"] = 1
    te["target"] = -1
    df = pd.concat([tr, te], ignore_index=True)
    df["row_id"] = np.arange(len(df))
    df["has_pos"] = df.groupby("search_id")["target"].transform("max") > 0

    TOK = re.compile(r"[a-zа-я0-9]+")


    def stem(t):
        return t[:5] if (len(t) > 5 and not t.isdigit()) else t


    def toks(s):
        return [stem(x) for x in TOK.findall(s.lower().replace("ё", "е"))]


    def make_tokens(q, t):
        qt, tt = toks(q), toks(t)
        out = ["t:" + x for x in tt]
        out += ["b:" + a + "_" + b for a, b in zip(tt, tt[1:])]
        if tt:
            out.append("f:" + tt[0])
        out.append("n:%d" % min(len(tt), 15))
        qs = set(qt)
        for x in tt:
            if x in qs:
                out.append("m:" + x)
            else:
                out += ["x:" + a + "|" + x for a in qt[:4]]
        for a in qt:
            if a not in set(tt):
                out.append("miss:" + a)
        return out


    pairs = df[["query", "title"]].drop_duplicates().reset_index(drop=True)
    pairs["pid"] = np.arange(len(pairs))
    toklists = [make_tokens(q, t) for q, t in zip(pairs["query"].fillna(""), pairs["title"].fillna(""))]
    print("tokens", time.time() - t0, flush=True)
    H = FeatureHasher(n_features=2 ** 22, input_type="string", alternate_sign=False)
    X_pairs = H.transform(toklists).tocsr()
    X_pairs.data = np.minimum(X_pairs.data, 1.0)
    df = df.merge(pairs[["query", "title", "pid"]], on=["query", "title"], how="left").sort_values("row_id")
    X = X_pairs[df["pid"].to_numpy()]
    print("hashed", X.shape, time.time() - t0, flush=True)

    y = (df["target"].to_numpy() > 0).astype(int)
    w = np.where(df["target"].to_numpy() == 3, 3.0, 1.0)
    is_test = df["is_test"].to_numpy() == 1
    has_pos = df["has_pos"].to_numpy()
    day = df["day"].to_numpy()
    pred = np.zeros(len(df))
    C = 0.1
    for d in [0, 1, 2, 3, 4, "test"]:
        if d == "test":
            trm = (~is_test) & has_pos
            prm = is_test
        else:
            trm = (~is_test) & has_pos & (day != d)
            prm = (~is_test) & (day == d)
        m = LogisticRegression(C=C, solver="lbfgs", max_iter=300)
        m.fit(X[trm], y[trm], sample_weight=w[trm])
        pred[prm] = m.decision_function(X[prm])
        print("fold", d, time.time() - t0, flush=True)
    out = pd.DataFrame({"row_id": df["row_id"].to_numpy(), "bow": pred})
    out.to_parquet("work/component_a/bow.parquet")


def component_a_text_features():
    # Признаки текстовой модели внутри выдачи
    import pandas as pd
    df = pd.read_parquet("work/component_a/feats.parquet", columns=["row_id", "search_id"]).merge(pd.read_parquet("work/component_a/bow.parquet"), on="row_id")
    g = df.groupby("search_id").bow
    df["bow_dm"] = df.bow - g.transform("mean")
    df["bow_rk"] = g.rank(pct=True, ascending=False)
    df["bow_dmax"] = df.bow - g.transform("max")
    df.drop(columns=["search_id"]).to_parquet("work/component_a/bow_f.parquet")


def component_a_context():
    # Статистики повторных показов
    import sys

    import numpy as np
    import pandas as pd

    seed = 0
    KEY = "u1"
    SUF = "" if KEY == "u1" else KEY
    NG = 3
    cols = ["row_id", "search_id", "item_id", "day", "is_test", "pctr", "logit_pctr", "user_views_7d", "user_known",
            "location_id", "log_price",
            "user_logcat_views_7d", "user_logcat_median_view_price_7d", "user_logcat_view_share_7d"]
    df = pd.read_parquet("work/component_a/feats.parquet", columns=cols)
    q = pd.concat([pd.read_parquet("work/component_a/train.parquet", columns=["query"]),
                   pd.read_parquet("work/component_a/test.parquet", columns=["query"])], ignore_index=True)["query"]
    df["qid"] = pd.factorize(q)[0]


    ucols = ["location_id", "user_views_7d", "user_known"]
    if KEY == "u2":
        ucols += ["user_logcat_views_7d", "user_logcat_median_view_price_7d", "user_logcat_view_share_7d"]
    df["uid"] = df.groupby(ucols, dropna=False, sort=False).ngroup()
    df["item"] = pd.factorize(df["item_id"])[0]

    rng = np.random.default_rng(seed)
    sids = df.loc[df.is_test == 0, "search_id"].unique()
    grp = pd.Series(rng.integers(0, NG, len(sids)), index=sids)
    df["grp"] = df["search_id"].map(grp).fillna(NG).astype(int)
    df["regime"] = np.select([df.day <= 2, df.day == 3], [0, 1], 2)
    full = df[["row_id", "grp", "regime"]].copy()

    df = df[df["pctr"] > 0].reset_index(drop=True)

    x = df["logit_pctr"].to_numpy()
    out = pd.DataFrame({"row_id": df["row_id"].to_numpy()})


    def ctx(keys, pre):
        g = df.groupby(keys, sort=False)["logit_pctr"]
        cnt = g.transform("size").to_numpy()
        s = g.transform("sum").to_numpy()
        n_o = cnt - 1
        with np.errstate(invalid="ignore", divide="ignore"):
            o_mean = np.where(n_o > 0, (s - x) / np.maximum(n_o, 1), np.nan)

        order = np.lexsort((x, g.ngroup().to_numpy()))
        gid = g.ngroup().to_numpy()[order]
        xs = x[order]
        first = np.r_[True, gid[1:] != gid[:-1]]
        last = np.r_[gid[1:] != gid[:-1], True]

        gmax = pd.Series(xs).groupby(gid).transform("max").to_numpy()
        gmin = pd.Series(xs).groupby(gid).transform("min").to_numpy()
        prev_val = np.r_[np.nan, xs[:-1]]
        next_val = np.r_[xs[1:], np.nan]
        second_max = pd.Series(np.where(last, prev_val, np.nan)).groupby(gid).transform("max").to_numpy()
        second_min = pd.Series(np.where(first, next_val, np.nan)).groupby(gid).transform("min").to_numpy()
        o_max_s = np.where(last, second_max, gmax)
        o_min_s = np.where(first, second_min, gmin)
        o_max = np.empty_like(x)
        o_min = np.empty_like(x)
        o_max[order] = o_max_s
        o_min[order] = o_min_s
        o_max[n_o == 0] = np.nan
        o_min[n_o == 0] = np.nan
        rmin = g.rank(method="min").to_numpy()
        rmax = g.rank(method="max").to_numpy()
        out[f"{pre}_n"] = n_o
        out[f"{pre}_dev_mean"] = x - o_mean
        out[f"{pre}_dev_max"] = x - o_max
        out[f"{pre}_dev_min"] = x - o_min
        out[f"{pre}_n_higher"] = np.where(n_o > 0, cnt - rmax, np.nan)
        out[f"{pre}_n_lower"] = np.where(n_o > 0, rmin - 1, np.nan)
        out[f"{pre}_frac_higher"] = out[f"{pre}_n_higher"] / np.maximum(n_o, 1)
        return o_mean


    o_mean = ctx(["grp", "day", "item"], "sd")
    out["sd_o_mean"] = o_mean
    tmp = pd.Series(o_mean).groupby(df["search_id"].to_numpy())
    out["sd_o_mean_dm"] = o_mean - tmp.transform("mean").to_numpy()
    ctx(["grp", "day", "item", "uid"], "su")
    ctx(["grp", "day", "item", "qid"], "sq")
    ctx(["grp", "item"], "ad")

    for k, sh in [("prev", -1), ("next", 1)]:
        a = df.groupby(["grp", "item", "day"])["logit_pctr"].agg(["mean", "size"]).reset_index()
        a["day"] = a["day"] - sh
        m = df[["grp", "item", "day"]].merge(a, on=["grp", "item", "day"], how="left")
        out[f"{k}_n"] = m["size"].fillna(0).to_numpy()
        out[f"{k}_dev"] = x - m["mean"].to_numpy()

    out["s_frac_ctx"] = pd.Series(out["sd_n"].to_numpy() > 0).groupby(df["search_id"].to_numpy()).transform("mean").to_numpy()

    us = df.groupby(["grp", "day", "uid"])["search_id"].transform("nunique")
    out["u_nsearch"] = us.to_numpy()
    out = full.merge(out, on="row_id", how="left")
    out.to_parquet(f"work/component_a/f3{SUF}_s{seed}.parquet")


def component_a_gaps():
    # Различия оценок pctr
    import sys

    import numpy as np
    import pandas as pd

    seed = 0
    KEY = "u1"
    SUF = "" if KEY == "u1" else KEY
    cols = ["row_id", "search_id", "item_id", "day", "is_test", "pctr", "logit_pctr", "user_views_7d", "user_known",
            "location_id",
            "user_logcat_views_7d", "user_logcat_median_view_price_7d", "user_logcat_view_share_7d"]
    df = pd.read_parquet("work/component_a/feats.parquet", columns=cols)
    grp = pd.read_parquet(f"work/component_a/f3_s{seed}.parquet", columns=["row_id", "grp"])
    df = df.merge(grp, on="row_id")
    all_rows = df[["row_id"]].copy()
    q = pd.concat([pd.read_parquet("work/component_a/train.parquet", columns=["query"]),
                   pd.read_parquet("work/component_a/test.parquet", columns=["query"])], ignore_index=True)["query"]
    df["qid"] = pd.factorize(q)[0]


    ucols = ["location_id", "user_views_7d", "user_known"]
    if KEY == "u2":
        ucols += ["user_logcat_views_7d", "user_logcat_median_view_price_7d", "user_logcat_view_share_7d"]
    df["uid"] = df.groupby(ucols, dropna=False, sort=False).ngroup()
    df["item"] = pd.factorize(df["item_id"])[0]
    df = df[df["pctr"] > 0].reset_index(drop=True)
    x = df["logit_pctr"].to_numpy().astype(np.float64)
    out = pd.DataFrame({"row_id": df["row_id"].to_numpy()})


    def seq(keys, pre):
        gid = df.groupby(keys, sort=False).ngroup().to_numpy()
        order = np.lexsort((x, gid))
        gs, xs = gid[order], x[order]
        new = np.r_[True, (gs[1:] != gs[:-1]) | (xs[1:] != xs[:-1])]
        uidx = np.cumsum(new) - 1
        ug, ux = gs[new], xs[new]
        same_next = np.r_[ug[1:] == ug[:-1], False]
        same_prev = np.r_[False, ug[1:] == ug[:-1]]
        nxt = np.where(same_next, np.r_[ux[1:], np.nan], np.nan)
        prv = np.where(same_prev, np.r_[np.nan, ux[:-1]], np.nan)
        gap_up = nxt - ux
        gap_dn = ux - prv
        s_up = pd.Series(gap_up)
        maxgap = s_up.groupby(ug).transform("max").to_numpy()

        rnk = s_up.groupby(ug).rank(method="first", ascending=False).to_numpy()
        sec = pd.Series(np.where(rnk == 2, gap_up, np.nan)).groupby(ug).transform("max").to_numpy()
        n_uniq = pd.Series(np.ones_like(ux)).groupby(ug).transform("sum").to_numpy()
        upos = pd.Series(ux).groupby(ug).cumcount().to_numpy()
        span = pd.Series(ux).groupby(ug).transform("max").to_numpy() - pd.Series(ux).groupby(ug).transform("min").to_numpy()
        cnt_rows = np.bincount(uidx)
        feats = {
            "gap_up": gap_up,
            "gap_dn": gap_dn,
            "maxgap": maxgap,
            "is_before_max": np.where(np.isnan(gap_up), 0, (gap_up >= maxgap - 1e-12)).astype(np.float32),
            "gap_up_rel": gap_up / (maxgap + 1e-9),
            "gap_up_vs_sec": gap_up - np.nan_to_num(sec, nan=0.0),
            "upos_rel": np.where(n_uniq > 1, upos / np.maximum(n_uniq - 1, 1), np.nan),
            "n_uniq": n_uniq,
            "span": span,
            "ties": cnt_rows - 1,
        }
        for k, v in feats.items():
            col = np.empty(len(x))
            col[order] = v[uidx]
            out[f"{pre}_{k}"] = col
        single = out[f"{pre}_n_uniq"].to_numpy() <= 1
        for k in ["gap_up", "gap_dn", "maxgap", "gap_up_rel", "gap_up_vs_sec", "upos_rel", "span"]:
            out.loc[single, f"{pre}_{k}"] = np.nan


    seq(["grp", "day", "item", "uid"], "qu")
    seq(["grp", "day", "item"], "qd")
    seq(["grp", "day", "item", "uid", "qid"], "quq")
    out = all_rows.merge(out, on="row_id", how="left")
    out.to_parquet(f"work/component_a/f4{SUF}_s{seed}.parquet")


def component_a_sequence():
    # Последовательность показов
    import sys

    import numpy as np
    import pandas as pd

    seed = 0
    KEY = "u1"
    SUF = "" if KEY == "u1" else KEY
    cols = ["row_id", "search_id", "item_id", "day", "is_test", "pctr", "logit_pctr", "item_age_days", "user_views_7d",
            "user_known", "location_id",
            "user_logcat_views_7d", "user_logcat_median_view_price_7d", "user_logcat_view_share_7d"]
    df = pd.read_parquet("work/component_a/feats.parquet", columns=cols)
    grp = pd.read_parquet(f"work/component_a/f3_s{seed}.parquet", columns=["row_id", "grp"])
    df = df.merge(grp, on="row_id")
    all_rows = df[["row_id"]].copy()
    q = pd.concat([pd.read_parquet("work/component_a/train.parquet", columns=["query"]),
                   pd.read_parquet("work/component_a/test.parquet", columns=["query"])], ignore_index=True)["query"]
    df["qid"] = pd.factorize(q)[0]


    ucols = ["location_id", "user_views_7d", "user_known"]
    if KEY == "u2":
        ucols += ["user_logcat_views_7d", "user_logcat_median_view_price_7d", "user_logcat_view_share_7d"]
    df["uid"] = df.groupby(ucols, dropna=False, sort=False).ngroup()
    df["item"] = pd.factorize(df["item_id"])[0]
    df = df[df["pctr"] > 0].reset_index(drop=True)
    x = df["logit_pctr"].to_numpy().astype(np.float64)
    tmin = df["item_age_days"].to_numpy().astype(np.float64) * 1440.0
    out = pd.DataFrame({"row_id": df["row_id"].to_numpy()})


    def timeseq(keys, pre):
        gid = df.groupby(keys, sort=False).ngroup().to_numpy()
        order = np.lexsort((x, tmin, gid))
        g, xs, ts = gid[order], x[order], tmin[order]
        same_prev = np.r_[False, g[1:] == g[:-1]]
        same_next = np.r_[g[1:] == g[:-1], False]
        xp = np.where(same_prev, np.r_[np.nan, xs[:-1]], np.nan)
        xn = np.where(same_next, np.r_[xs[1:], np.nan], np.nan)
        tp = np.where(same_prev, np.r_[np.nan, ts[:-1]], np.nan)
        tn = np.where(same_next, np.r_[ts[1:], np.nan], np.nan)
        s = pd.Series(xs)
        gb = s.groupby(g)
        pos = gb.cumcount().to_numpy()
        size = gb.transform("size").to_numpy()
        cmax_before = pd.Series(np.where(True, xs, xs)).groupby(g).cummax().to_numpy()
        cmax_before = np.where(same_prev, pd.Series(cmax_before).groupby(g).shift(1).to_numpy(), np.nan)

        rs = pd.Series(xs[::-1])
        rg = g[::-1]
        rcmax = rs.groupby(rg).cummax().to_numpy()
        rcmax_shift = pd.Series(rcmax).groupby(rg).shift(1).to_numpy()[::-1]
        rcmin = rs.groupby(rg).cummin().to_numpy()
        rcmin_shift = pd.Series(rcmin).groupby(rg).shift(1).to_numpy()[::-1]
        last = gb.transform("last").to_numpy()
        first = gb.transform("first").to_numpy()
        dnext = xn - xs

        mj = pd.Series(dnext).groupby(g).transform("max").to_numpy()
        feats = {
            "n": size - 1,
            "n_after": size - 1 - pos,
            "dnext": dnext,
            "dprev": xs - xp,
            "tnext": tn - ts,
            "tprev": ts - tp,
            "dmax_after": rcmax_shift - xs,
            "dmin_after": rcmin_shift - xs,
            "dmax_before": xs - cmax_before,
            "dlast": np.where(size > 1, last - xs, np.nan),
            "dfirst": np.where(size > 1, xs - first, np.nan),
            "is_max_jump": np.where(np.isnan(dnext), np.nan, (dnext >= mj - 1e-12).astype(float)),
            "jump_rel": dnext / (np.abs(mj) + 1e-6),
        }
        for k, v in feats.items():
            col = np.empty(len(x))
            col[order] = v
            out[f"{pre}_{k}"] = col


    timeseq(["grp", "day", "uid", "item"], "tu")
    timeseq(["grp", "day", "item"], "td")
    timeseq(["grp", "uid", "item"], "tua")
    out = all_rows.merge(out, on="row_id", how="left")
    out.to_parquet(f"work/component_a/f5{SUF}_s{seed}.parquet")


def component_a_ranker():
    # Обучение первого ранкера
    import json
    import sys
    import time

    import lightgbm as lgb
    import numpy as np
    import pandas as pd

    cfg = {"seeds": [0], "rounds": 1500, "out": "generated/component_a.csv"}
    seeds = cfg.get("seeds", [0])
    rounds = cfg.get("rounds", 1500)
    out_path = cfg.get("out", "submission.csv")

    DROP = {"search_id", "item_id", "target", "is_test", "row_id", "day", "has_pos", "category", "location_id", "grp",
            "item_freq_day", "item_freq_day_rk", "item_nq"}
    DROP |= set(cfg.get("drop", []))
    params = dict(objective="rank_xendcg", metric="ndcg", eval_at=[10], label_gain=[0, 1, 2, 3],
                  learning_rate=0.03, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.5,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=10)
    params.update(cfg.get("params", {}))

    base = pd.read_parquet("work/component_a/feats.parquet")
    bow = pd.read_parquet("work/component_a/bow_f.parquet")
    base = base.merge(bow, on="row_id", how="left")
    test_pred = None
    for seed in seeds:
        t0 = time.time()
        df = base
        for name in ["f3", "f4", "f5"]:
            e = pd.read_parquet(f"work/component_a/{name}_s{seed}.parquet")
            df = df.merge(e, on="row_id", how="left")
        df = df.sort_values(["search_id", "item_id"]).reset_index(drop=True)
        tr = df[df.is_test == 0]
        tr = tr[tr.groupby("search_id")["target"].transform("max") > 0]
        te = df[df.is_test == 1]
        feats = [c for c in df.columns if c not in DROP]
        dtr = lgb.Dataset(tr[feats], tr.target, group=tr.groupby("search_id", sort=False).size().to_numpy())
        p = dict(params, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
        m = lgb.train(p, dtr, rounds)
        pred = pd.Series(m.predict(te[feats]), index=te.row_id.to_numpy())
        pd.DataFrame({"row_id": pred.index, "pred": pred.to_numpy()}).to_parquet(f"work/component_a/test_pred_s{seed}.parquet")

        rk = pred.groupby(te.search_id.to_numpy()).rank(pct=True)
        test_pred = rk if test_pred is None else test_pred + rk
        print(f"seed {seed}: {len(feats)} feats, trained on {len(tr)} rows, {time.time() - t0:.0f}s", flush=True)
        del df, tr, te, dtr, m

    keys = base.loc[base.is_test == 1, ["row_id", "search_id", "item_id"]].set_index("row_id")
    keys["score"] = test_pred.reindex(keys.index).to_numpy() / len(seeds)
    sub = pd.read_csv("data/sample_submission.csv", dtype={"search_id": "string", "item_id": "string"},
                      keep_default_na=False)[["search_id", "item_id"]]
    sub = sub.merge(keys, on=["search_id", "item_id"], how="left", validate="one_to_one")
    assert sub.score.notna().all() and np.isfinite(sub.score).all() and len(sub) == len(keys)
    sub.to_csv(out_path, index=False, float_format="%.8f")
    print("wrote", out_path, len(sub))


from scipy.special import ndtri
from pack_submission import align_predictions, pack_submission

def normalize(frame, scores):
    p = pd.Series(np.asarray(scores))
    g = p.groupby(frame.search_id.to_numpy(), sort=False)
    return ((p - g.transform('mean')) / (g.transform('std').fillna(0) + 1e-8)).to_numpy()

def build_submission(first_csv, cache, template_csv, config, output):
    cache, output = Path(cache), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    meta = pd.read_parquet(cache/'meta.parquet')
    rows = np.flatnonzero((meta.is_test == 1).to_numpy())
    test = meta.loc[meta.is_test == 1, ['search_id', 'item_id']].reset_index(drop=True)
    own = np.zeros(len(test), dtype=np.float64)
    for name, weight in config['weights'].items():
        np.testing.assert_array_equal(np.load(cache/f'rows_{name}.npy'), rows)
        own += weight * normalize(test, np.load(cache/f'pred_{name}.npy'))
    first = pd.read_csv(first_csv, usecols=['search_id', 'item_id', 'score'],
                        dtype={'search_id': 'string', 'item_id': 'string'}, keep_default_na=False)
    assert len(first) == len(test)
    aligned = test.merge(first, on=['search_id', 'item_id'], how='left', sort=False, validate='one_to_one')
    assert np.isfinite(aligned.score).all()
    sizes = test.groupby('search_id', sort=False).item_id.transform('size').to_numpy()
    ranks = aligned.score.groupby(test.search_id.to_numpy(), sort=False).rank(method='average', ascending=False).to_numpy()
    # Первый компонент сохраняет ранги: переводим их в нормальные квантили.
    first_normal = ndtri((sizes - ranks + 0.5) / sizes)
    fused = 0.75 * first_normal + 0.25 * normalize(test, own)
    assert np.isfinite(fused).all()
    # При равных скорах соблюдаем лексикографический порядок item_id.
    q = pd.factorize(test.search_id, sort=True)[0]
    item = pd.factorize(test.item_id, sort=True)[0]
    order = np.lexsort((item, -fused, q))
    oq = q[order]
    starts = np.r_[0, np.flatnonzero(oq[1:] != oq[:-1]) + 1]
    position = np.arange(len(order)) - np.repeat(starts, np.diff(np.r_[starts, len(order)]))
    score = np.empty(len(test), dtype=np.int32)
    score[order] = sizes[order] - position
    result = test.assign(score=score)
    template = pd.read_csv(template_csv, usecols=['search_id', 'item_id'], dtype='string', keep_default_na=False)
    assert len(result) == len(template)
    result = template.merge(result, on=['search_id', 'item_id'], how='left', sort=False, validate='one_to_one')
    assert not result[['search_id', 'item_id']].duplicated().any()
    assert np.isfinite(result.score).all()
    result[['search_id', 'item_id']] = result[['search_id', 'item_id']].astype('string')
    pd.testing.assert_frame_equal(result[['search_id', 'item_id']], template)
    result.to_csv(output/'submission.csv', index=False)
    packed = pack_submission(align_predictions(template, result))
    (output/'submission-top10.txt').write_text(packed, encoding='ascii')
    print('Сохранено:', output/'submission.csv', output/'submission-top10.txt')
    return packed


CONFIG = {'models': {'full_plain_s0': {'full': True, 'context_seed': 0, 'rounds': 250, 'fixed': True, 'seed': 2026, 'extra_params': {'feature_fraction': 0.55}}, 'full_bow_s0': {'full': True, 'context_seed': 0, 'rounds': 550, 'fixed': True, 'seed': 2026, 'extra_params': {'feature_fraction': 0.55}, 'bow': 'full'}, 'full_plain_s1': {'full': True, 'context_seed': 1, 'rounds': 250, 'fixed': True, 'seed': 2027, 'extra_params': {'feature_fraction': 0.55}}, 'full_bow_s1': {'full': True, 'context_seed': 1, 'rounds': 550, 'fixed': True, 'seed': 2027, 'extra_params': {'feature_fraction': 0.55}, 'bow': 'full'}, 'full_cat_s0': {'full': True, 'context_seed': 0, 'bow': 'full', 'kind': 'cat', 'rounds': 600, 'fixed': True}}, 'weights': {'full_plain_s0': 0.10625, 'full_bow_s0': 0.31875, 'full_plain_s1': 0.10625, 'full_bow_s1': 0.31875, 'full_cat_s0': 0.15}}


# Отдельные процессы освобождают память после каждого этапа.
def call_worker(name):
    import os
    import subprocess
    import sys
    env = os.environ.copy()
    env['PYTHONHASHSEED'] = '0'
    env['AVITO_DATA'] = str(ROOT/'data')
    subprocess.run([sys.executable, __file__, '--worker', name], cwd=ROOT, env=env, check=True)


def worker(name):
    if name.startswith('a_'):
        globals()['component_a_' + name[2:]]()
    elif name == 'b_base':
        base_features(read_raw())
    elif name.startswith('b_context'):
        context_features(read_raw(), int(name[-1]))
    elif name == 'b_text':
        d = read_raw()
        x = hashed_text(d, bits=19)
        del d
        gc.collect()
        meta = pd.read_parquet(CACHE/'meta.parquet')
        text_stack(meta, x, (meta.is_test == 0).to_numpy(),
                   (meta.is_test == 1).to_numpy(), 'full')
    elif name in CONFIG['models']:
        train(name, **CONFIG['models'][name])
    elif name == 'blend':
        build_submission(ROOT/'generated/component_a.csv', CACHE,
                         ROOT/'data/sample_submission.csv', CONFIG, ROOT/'generated')
    else:
        raise ValueError(name)


def run(stage='all'):
    if stage in ['all', 'features']:
        for f in ['train.csv.gz', 'test.csv.gz', 'sample_submission.csv']:
            if not (ROOT/'data'/f).exists():
                raise FileNotFoundError(f'Положите {f} в {ROOT / "data"}')
        (ROOT/'work/component_a').mkdir(parents=True, exist_ok=True)
        (ROOT/'generated').mkdir(exist_ok=True)
        for name in ['load', 'features', 'text', 'text_features', 'context', 'gaps', 'sequence']:
            call_worker('a_' + name)
        for name in ['b_base', 'b_context0', 'b_context1', 'b_text']:
            call_worker(name)
    if stage in ['all', 'train']:
        (ROOT/'generated').mkdir(exist_ok=True)
        call_worker('a_ranker')
        for name in CONFIG['models']:
            call_worker(name)
    if stage in ['all', 'predict']:
        call_worker('blend')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['all', 'features', 'train', 'predict'], default='all')
    parser.add_argument('--worker', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
    else:
        run(args.stage)
