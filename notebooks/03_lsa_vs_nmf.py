"""LSA vs NMF on the same stanza TF-IDF matrix (k = 6, 8, 10). Reuses the data-preparation cells of
04_bertopic_zeroshot.ipynb so the stanzas are identical. Run from this folder:  python 03_lsa_vs_nmf.py
Needs: pandas, numpy, scikit-learn, gensim. Writes lsa_vs_nmf.json."""
import json, os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD, NMF
from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel

nb = json.load(open('04_bertopic_zeroshot.ipynb'))
g = {'SEED': 0, 'FIX_TICKETS': True, 'RAW_DIR': 'data/raw', 'RESULTS': {}}
os.makedirs('data/raw', exist_ok=True)
exec('import os, re, glob, urllib.request\nimport numpy as np, pandas as pd\n'
     'from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer, ENGLISH_STOP_WORDS', g)
for i in [3, 4, 5, 7]:                      # download, clean, segment, language filter + stop list
    exec(''.join(nb['cells'][i]['source']), g)
segs, VEC_ARGS = g['segs'], g['VEC_ARGS']

tf = TfidfVectorizer(sublinear_tf=True, **VEC_ARGS)
X = tf.fit_transform(segs.text); terms = np.array(tf.get_feature_names_out())
an = tf.build_analyzer(); V = set(terms)
toks = [[w for w in an(t) if w in V] for t in segs.text]; dic = Dictionary(toks)
cv = lambda tops: np.mean(CoherenceModel(topics=tops, texts=toks, dictionary=dic, coherence='c_v',
                                         window_size=20, processes=1).get_coherence_per_topic())
out = {}
for k in [6, 8, 10]:
    svd = TruncatedSVD(k, random_state=0).fit(X); C = svd.components_
    nmf = NMF(k, init='nndsvda', random_state=0, max_iter=500).fit(X)
    lsa_tops = [list(terms[np.argsort(-r)[:10]]) for r in C]
    nmf_tops = [list(terms[np.argsort(-r)[:10]]) for r in nmf.components_]
    dom = np.bincount(np.abs(svd.transform(X)).argmax(1), minlength=k) / len(segs)
    domn = np.bincount(nmf.transform(X).argmax(1), minlength=k) / len(segs)
    out[k] = {'lsa_cv': float(cv(lsa_tops)), 'nmf_cv': float(cv(nmf_tops)), 'lsa_neg_share': float((C < 0).mean()),
              'lsa_biggest': float(dom.max()), 'nmf_biggest': float(domn.max())}
    print(k, out[k])
json.dump(out, open('lsa_vs_nmf.json', 'w'), indent=1)
