# Is Every Hit a Love Song? Topic models and zero-shot classification on Billboard Hot 100 lyrics

Code for the EE400/EE598 final project of Yi (Kyle) Wang, Autumn 2026.

**Question:** Which topic model best discovers distinct, interpretable themes in popular song lyrics, and how
accurately can zero-shot classification assign those themes?

**Data:** Billboard Year-End Hot 100 lyrics, 2000–2024, from
[tmelo-uea/billboard-hot100-lyrics](https://github.com/tmelo-uea/billboard-hot100-lyrics) (T. de Melo). Every notebook
downloads the 25 yearly CSV files itself; nothing needs to be uploaded except where noted below.

## Which notebook does what

The workflow has four phases (Fig. 1 of the report): prepare, explore, classify, synthesize. Every notebook repeats
the same preparation cells (download, clean, split into stanzas, language filter, stop list), so each one can run on
its own and they all see the same 14,149 stanzas.

| Step | File | Phase | What it does | Report sections |
|---|---|---|---|---|
| 1 | `notebooks/01_kmeans.ipynb` | Prepare, Explore | Cleaning and segmentation, corpus statistics, k-means on TF-IDF + LSA (100 dims): whole-corpus sweep, then the "readily similar" 24% subset (screening runs, k sweep, silhouette per cluster, human review). Writes `outputs_m3v2/`. | II-A to II-D, III-A |
| 2 | `notebooks/02_lda_nmf.ipynb` | Explore | LDA on songs vs stanzas (k sweep with 3 seeds, alpha/eta grid, perplexity, C_v, NPMI, human review, word co-occurrence) and NMF on stanzas (k sweep, reconstruction error, stability, loss variants, language patterns). Set `RUN_SWEEPS = False` to reuse saved sweeps. Writes `outputs_m4/`. | III-B, III-C |
| 3 | `notebooks/03_lsa_vs_nmf.py` | Explore | LSA vs NMF on the same TF-IDF matrix (k = 6, 8, 10): C_v, share of negative weights, size of the largest component. Needs `04_bertopic_zeroshot.ipynb` in the same folder (it reuses its preparation cells). | III-C |
| 4 | `notebooks/04_bertopic_zeroshot.ipynb` | Explore, Classify, Synthesize | BERTopic with Qwen3-Embedding-0.6B (UMAP + HDBSCAN sweep, seed stability, human review), comparison with k-means/LDA/NMF (NMI, word overlap, theme coverage), and zero-shot classification (BART-MNLI, DeBERTa-v3 zero-shot, MPNet and Qwen3 similarity, ensemble; plain vs topic-word codebooks; pilot/test split; micro/macro/weighted F1, Cohen's kappa, false positive rate; runs without the catch-all themes). Copy `data/hand_labels.csv` and the `outputs_m3v2/` folder from step 1 into the folder it runs in. Writes `outputs_m5v3/`. | III-D to III-F, IV |
| 5 | `notebooks/05_embedding_model_comparison.ipynb` | Explore | Why Qwen3: BERTopic and zero-shot with all-MiniLM-L6-v2, all-mpnet-base-v2, bge-base-en-v1.5 and Qwen3-Embedding-0.6B at the same settings. | III-D |
| 6 | `report_figures/make_report_figures.py` | Synthesize | Draws Figs. 1–5 of the report from the `results.json` files written by steps 1, 2 and 4 (edit the paths at the top). | all figures |

`data/hand_labels.csv` holds the 150 hand-labeled stanzas (30 pilot, 120 test) used as ground truth for zero-shot
classification; `data/label_changes.csv` lists the 13 labels changed during review.

## Running

Google Colab is the easiest: open a notebook, choose Runtime > Change runtime type > GPU (T4) for step 4 and 5, upload
the files named above, and Run all. On a GPU, step 4 takes about 10 minutes; on a CPU the Qwen3 embedding alone takes
over an hour. Steps 1–3 run on a CPU in 5–25 minutes. Packages: pandas, numpy, scikit-learn, gensim, matplotlib,
wordcloud, bertopic, umap-learn, hdbscan, sentence-transformers, transformers, torch.

Note: UMAP results depend on the machine and library versions even with a fixed seed, so a rerun of step 4 can give a
somewhat different number of BERTopic topics than the 12 reported (one rerun gave 8). The zero-shot step does not use
UMAP, so its scores do not depend on this.
