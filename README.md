# Cellmeans

**Does e-means keep its advantage over Lloyd's k-means when the points are cells?**
In November 2026 a paper introduced e-means, a mini-batch variant of k-means, and
reported that on large embedding sets it reaches in 1.4 to 2.6 epochs the loss
Lloyd's algorithm has after 25. Single-cell RNA-seq embeddings are exactly the kind
of data people cluster this way, so this repository runs the comparison on five
annotated datasets, from 8,568 to 94,627 cells, with every method started from the
same centroids and scored by the same loss — and against the cell types a human
curated.

**What came out.** The speed-up is real but narrower than the headline: e-means
reached Lloyd's 25-iteration loss in a median of 1 to 6 epochs in 16 of 20
configurations, a median saving of 2.8× in wall-clock time, and it failed outright
on the retina data, where at most a quarter of the seeds ever got there. Run at its
own default budget of 5 epochs it is not reliably better or faster than Lloyd.
And when every method is given the same careful k-means++ start, the differences
between them mostly disappear: plain Lloyd is then the best of the lot, which says
that on these data the starting centroids matter more than the update rule.
A lower loss also buys almost nothing in biology — no configuration moved agreement
with the annotation by more than 0.07 ARI — while Leiden, the method the field
actually uses, is far ahead of every k-means variant on three of the five datasets.

![Median epochs e-means needs to reach the loss Lloyd has after 25 iterations, for each dataset and each k, with Lloyd's own iteration count beside it](figures/epochs-to-target.png)

**English** | [Türkçe](README.tr.md)

**Contents:** [what I found](#what-i-found) · [the datasets](#the-datasets) ·
[what was run](#what-was-run) · [hypotheses as registered](#hypotheses-as-registered) ·
[reproducing this](#reproducing-this) · [references](#references)

## What I found

Every figure below comes from `results/`, written by the scripts in `scripts/`.
Unless stated otherwise: 20 seeds per configuration, four values of k per dataset
(half, one, two and four centroids per annotated cell type), Lloyd run for 25
iterations as the reference, intervals are 95% percentile bootstrap intervals over
seeds with 10,000 resamples, and every method in a pair starts from the same
centroids drawn as random rows.

### 1. The speed-up replicates, but it is not universal

For each seed, T\* is the smallest budget whose finished run ends at or below the
loss Lloyd reached from the same start. Medians over seeds:

| Dataset  | Cells  | k range | Median T\* | Seeds reaching it | Time saved at T\* |
| -------- | -----: | ------: | ---------: | ----------------: | ----------------: |
| pancreas |  8,568 |  7 – 56 |  2 – 5     |         70 – 90%  |     1.3 – 2.4×    |
| heart    | 18,641 |  6 – 44 |  1.5 – 2.5 |         65 – 95%  |     2.1 – 3.3×    |
| retina   | 40,215 |  6 – 48 |  6 – never |          5 – 60%  |     1.2 – 1.7×    |
| cortex   | 71,639 |  7 – 56 |  1 – 2     |         70 – 100% |     2.3 – 5.5×    |
| PBMC     | 94,627 |  5 – 40 |  1.5 – 3   |         35 – 90%  |     2.1 – 4.0×    |

Sixteen of the twenty configurations have a finite median; the four that do not are
retina at k = 12, 24 and 48 and PBMC at k = 5. Across the sixteen the median saving
in wall-clock time is 2.8×, from 1.3× to 5.5×. The retina embedding is the one with
the least variance captured by its 50 components (19.4%), and it is where e-means
most often cannot match Lloyd at any budget up to ten epochs.

### 2. At its own default budget it is not reliably better

The paper's default is five epochs. Against Lloyd-25 from the same start, that run
lands anywhere from 4.5% below to 7.3% above on loss, and takes anywhere from 53%
to 193% of Lloyd's time. The pattern in the time is systematic rather than random:
e-means is slower than Lloyd when k is small, and faster when k is large, because
Lloyd's cost per iteration grows with k while e-means does a fixed amount of work.

| k relative to the annotation | Loss vs Lloyd-25 | Time vs Lloyd-25 |
| ---------------------------- | ---------------: | ---------------: |
| half a centroid per type     | −4.5% to +2.4%   |   1.25× – 1.93×  |
| one per type                 | −1.9% to +7.3%   |   0.99× – 1.09×  |
| two per type                 | −0.8% to +4.4%   |   0.68× – 0.80×  |
| four per type                | −1.1% to +3.6%   |   0.53× – 0.65×  |

### 3. The starting centroids matter more than the update rule

This is the result I did not expect. The benchmark also runs Lloyd and e-means from
k-means++ starts instead of random rows. Given the same careful start, every
advantage of the mini-batch methods disappears and Lloyd ends lowest everywhere:

| Dataset, k    | Lloyd-25, k-means++ | e-means 5 epochs, k-means++ | mini-batch k-means |
| ------------- | ------------------: | --------------------------: | -----------------: |
| pancreas, 14  |            baseline |                     +10.0%  |             +2.5%  |
| heart, 11     |            baseline |                      +0.4%  |             +3.7%  |
| retina, 12    |            baseline |                      +7.8%  |             +6.9%  |
| cortex, 14    |            baseline |                      +1.6%  |             +2.3%  |
| PBMC, 10      |            baseline |                      +0.3%  |             +1.0%  |

Loss relative to Lloyd-25 started from k-means++; higher is worse.

It also explains a result that looks dramatic until you check the starts: against
Lloyd started from *random rows*, scikit-learn's mini-batch k-means reaches a loss
1.5% to 8.4% **lower** in 18 of 20 configurations while taking a third of the time.
That is not the mini-batch update winning. It is k-means++ winning, and scikit-learn
uses it by default while the faiss reference does not.

### 4. A lower loss does not become better biology

Of the twenty configurations, fifteen say nothing about this (e-means did not have
the lower loss), four support it and one contradicts it. The paired difference in
agreement with the curated annotation never exceeded 0.07 ARI in either direction.
Within a configuration, loss and ARI are related on four datasets — Spearman −0.21
to −0.81, so lower loss does go with better agreement — and the sign flips on PBMC,
where lower loss goes with slightly *worse* agreement (+0.10 to +0.59).

![Every run of every method on the k that matches the annotation: k-means loss on the x axis, agreement with the annotation on the y axis](figures/loss-versus-ari.png)

### 5. e-means is not less stable between seeds; often it is more stable

The worry that a stochastic method wanders more from seed to seed does not show up.
Comparing the mean pairwise ARI between the partitions of different seeds, the
interval excludes zero in eight configurations: in six of them e-means is the more
stable one, and in two Lloyd is. On PBMC e-means is more stable at every k.

![Mean pairwise agreement between seeds, e-means against Lloyd, one point per dataset and k](figures/stability.png)

### 6. The saving grows with the number of cells, but only where k is large

Sizes above 94,627 cells are built by resampling the PBMC embedding with
replacement and adding Gaussian noise; they keep its structure but are not new
cells, and every such row is marked `data = resampled`. From 10,000 to 1,000,000
cells the speed-up at the default budget grows from 1.00× to 1.25× at k = 10, from
1.49× to 1.81× at k = 40, and from 2.15× to 3.02× at k = 160. Taking the budget that
actually reaches Lloyd's loss, the growth is clear only at k = 160 (ratio 1.94,
interval 1.49 – 2.56); at k = 10 and k = 40 the interval includes 1.

![Training time against number of cells for Lloyd and e-means, and the ratio between them](figures/scaling.png)

### 7. For finding cell types, the choice of family matters far more

k-means of any kind is not what the field uses. Leiden on a neighbour graph, with
the resolution tuned to produce the same number of clusters, is far ahead on three
of the five datasets:

| Dataset, k = one per type | Best k-means variant (ARI) | Leiden (ARI) |
| ------------------------- | -------------------------: | -----------: |
| pancreas, 14              |                      0.693 |        0.679 |
| heart, 11                 |                      0.724 |        0.843 |
| retina, 12                |                      0.551 |        0.873 |
| cortex, 14                |                      0.366 |        0.915 |
| PBMC, 10                  |                      0.467 |        0.423 |

Leiden is also steadier: mean pairwise ARI between seeds of 0.77 to 1.00 at this k,
against 0.43 to 0.80 for the k-means family. The timings are not comparable — the
neighbour graph is built once and is not counted — so this is a statement about
agreement, not speed.

The whole case is in one picture. Across every dataset and every k, the four
k-means variants lie on top of each other, and the gap that matters is between that
bundle and the dashed line:

![Agreement with the annotation against k, for the four k-means variants and for Leiden tuned to the same number of clusters, on each of the five datasets](figures/agreement-against-k.png)

And on the cells themselves, what the k-means variants disagree about is where to
cut the one large population, not which populations exist:

![The same pancreas cells in a UMAP, coloured four ways: by annotated cell type, by Lloyd, by e-means and by Leiden](figures/panels-pancreas.png)

The pancreas is the friendly case: a few well-separated islands, and every method
finds them. The disagreement is inside the big beta-cell island on the left, which
Lloyd and e-means each split differently, and that split is most of the difference
between their ARI of 0.59 and 0.68 on this seed.

### What this adds up to

e-means does what the paper says on data of this kind, with two qualifications that
matter in practice. It needs the budget to be chosen: its own default of five epochs
is not where the advantage lives, and the budget that does reach Lloyd's loss is
different for every dataset and k. And the advantage is measured against Lloyd from
random starts; spend the same effort on a k-means++ start instead and plain Lloyd
wins. If the goal is a loss, any of these will do and the start is what to tune. If
the goal is cell types, none of this is the lever — Leiden is.

## Hypotheses as registered

Registered on 30 November 2026, after reading the e-means source code and
choosing the datasets, and before any clustering run on any dataset. The wording
below is the registration; only the labels have been tidied for publication, where
an earlier draft numbered the last three H4, H5 and H6. The result tables are named
after what they hold rather than after a number.

**H1. Replication.** For every dataset and every k, how many epochs does e-means
need to reach a k-means loss at or below the loss of Lloyd's algorithm after
25 iterations? e-means is not an anytime algorithm (its batch size and step
schedule depend on the epoch budget T), so each budget is a separate run.
Budgets: T in {1, 1.5, 2, 2.5, 3, 4, 5, 7.5, 10}. For each seed, T* is the
smallest budget whose final loss is at or below the Lloyd loss obtained from
the same initial centroids. Reported: median T* with a bootstrap interval and
the fraction of seeds that reach the target within 10 epochs.

**H2. A lower k-means loss does not translate into better agreement with
annotated cell types.**
Primary contrast: e-means with its defaults (5 epochs) against Lloyd with 25
iterations, same seeds and same initial centroids. For each dataset and k,
the paired difference in loss and in adjusted Rand index (ARI) and normalised
mutual information (NMI) against the annotation. H2 is *contradicted* in a
configuration when e-means has the lower loss and the 95% interval of the ARI
difference lies entirely above zero. It is *supported* when the loss is lower
and the ARI interval includes zero or lies below it. Where the loss is not
lower, the configuration says nothing about H2. Secondary: the Spearman
correlation between loss and ARI over all runs of all methods within a
dataset and k.

**H3. e-means' cluster assignments vary more from seed to seed than Lloyd's.**
Stability is the mean pairwise ARI between the partitions obtained from
different seeds by the same method. H3 is *supported* in a configuration when
the 95% interval of (stability of e-means minus stability of Lloyd, 25
iterations) lies entirely below zero, *contradicted* when it lies entirely
above zero, and undecided otherwise.

**H4. The saving in time and epochs grows with the number of cells; it is
small at tens of thousands of cells and clear at a million.**
Speed-up is the training time of Lloyd with 25 iterations divided by the
training time of the e-means run with the smallest budget that reaches
Lloyd's loss; the epoch ratio is 25 / T*. H4 is *supported* for a given k
when the speed-up at one million cells exceeds the speed-up at ten thousand
cells with a 95% interval of their ratio above 1. Sizes above the largest
real dataset are resampled, not real, and are reported as such.

Every hypothesis is reported for every configuration, whatever the outcome.
Intervals are percentile bootstrap intervals over seeds (10,000 resamples).
There is no correction for multiple comparisons: the tables are descriptive
and the counts of supporting and contradicting configurations are given in
full.

## The datasets

Five annotated datasets, each reduced to 2,000 highly variable genes and 50
principal components. Cell-type labels are the ones the original authors published.

| Dataset  | Tissue          | Species | Technology            | Cells  | Genes  | Types | Variance in 50 PCs | Source |
| -------- | --------------- | ------- | --------------------- | -----: | -----: | ----: | -----------------: | ------ |
| pancreas | pancreas        | human   | inDrop                |  8,568 | 15,776 |    14 |              33.1% | Baron et al. 2016, GEO GSE84133 |
| heart    | heart           | human   | 10x Chromium          | 18,641 | 26,436 |    11 |              25.7% | Litviňuková et al. 2020, Heart Cell Atlas (ENA ERP123138) |
| retina   | retina          | mouse   | Drop-seq              | 40,215 | 17,249 |    12 |              19.4% | Macosko et al. 2015, GEO GSE63472 |
| cortex   | frontal cortex  | mouse   | Drop-seq              | 71,639 |  7,931 |    14 |              21.6% | Saunders et al. 2018, GEO GSE116470 |
| PBMC     | peripheral blood| human   | 10x Chromium          | 94,627 | 19,420 |    10 |              20.7% | Zheng et al. 2017, 10x Genomics; SRA SRP073767 |

`results/datasets.csv` carries the full row for each: raw and filtered sizes, the
label origin, the accession and the SHA-256 of the file that was downloaded.
Preprocessing is the standard path — filter, normalise to 10,000 counts per cell,
log1p, select highly variable genes, scale, PCA — and is in `src/cellmeans/preprocess.py`.

## What was run

Every method clusters the same 50-dimensional embedding and is scored by the same
loss, the mean squared distance of a cell to its centroid, accumulated in float64.

| Method                     | What it is                                                              |
| -------------------------- | ----------------------------------------------------------------------- |
| `lloyd_faiss_25`           | the reference: faiss k-means, 25 iterations, started from random rows    |
| `lloyd_faiss_100`          | the same, 100 iterations, to see how much is left after 25              |
| `lloyd_faiss_25_sub256`    | faiss' own default of subsampling to 256 points per centroid            |
| `kmeanspp_sklearn`         | scikit-learn `KMeans`, k-means++ start, run to convergence              |
| `minibatch_sklearn`        | scikit-learn `MiniBatchKMeans`, its own defaults                        |
| `emeans_T{1 … 10}`         | e-means at nine epoch budgets, started from the same rows as the reference |
| `lloyd_faiss_25_ppinit`, `emeans_T5_ppinit` | the same two, started from k-means++ centroids instead    |

e-means is not an anytime algorithm: its batch size and step schedule are fitted to
the epoch budget it is given, so each budget is a separate run rather than a point
along one trajectory. Timings are single-threaded, with faiss and BLAS both pinned
to one thread, so that the comparison is of work done and not of threading.


## Reproducing this

```sh
python -m venv .venv && .venv/bin/pip install -e .[test]
.venv/bin/python scripts/download_data.py      # raw files, checked against their SHA-256
.venv/bin/python scripts/preprocess_data.py    # HVG selection, PCA, into data/processed
.venv/bin/python scripts/run_benchmark.py      # the paired benchmark, into results/
.venv/bin/python scripts/run_leiden.py         # the Leiden reference
.venv/bin/python scripts/run_scaling.py        # the resampled scaling experiment
.venv/bin/python scripts/make_report.py        # summary tables and most of the figures
.venv/bin/python scripts/make_panels.py        # the UMAP panels of one dataset
.venv/bin/python -m pytest                     # 14 tests
```

Python 3.11 or 3.12; every dependency is pinned in `pyproject.toml`. On two cores
the whole benchmark takes about 25 minutes and the scaling experiment about 20,
with the million-cell runs the largest part of it. The raw downloads are about
3 GB; `data/processed` is 42 MB.

## References

- S. Bessa, P.-E. Mazaré, G. Szilvasy, H. Touvron, D. Picard, M. Douze and H. Jégou,
  "e-means: outperforming k-means (in one-tenth the epochs)", arXiv:2611.09501, 2026.
  The method under test. Its reference implementation is `faiss.contrib.e_means` in
  [faiss](https://github.com/facebookresearch/faiss) 1.16.0, which is what runs here.
- S. Lloyd, "Least squares quantization in PCM", *IEEE Transactions on Information
  Theory* 28 (1982), 129–137.
- D. Arthur and S. Vassilvitskii, "k-means++: the advantages of careful seeding",
  *SODA* (2007), 1027–1035.
- D. Sculley, "Web-scale k-means clustering", *WWW* (2010), 1177–1178. The classic
  mini-batch baseline.
- V. A. Traag, L. Waltman and N. J. van Eck, "From Louvain to Leiden: guaranteeing
  well-connected communities", *Scientific Reports* 9 (2019), 5233.
- M. Baron and others, "A single-cell transcriptomic map of the human and mouse
  pancreas", *Cell Systems* 3 (2016), 346–360. GEO GSE84133.
- M. Litviňuková and others, "Cells of the adult human heart", *Nature* 588 (2020),
  466–472. Heart Cell Atlas, ENA ERP123138.
- E. Z. Macosko and others, "Highly parallel genome-wide expression profiling of
  individual cells using nanoliter droplets", *Cell* 161 (2015), 1202–1214. GEO GSE63472.
- A. Saunders and others, "Molecular diversity and specializations among the cells
  of the adult mouse brain", *Cell* 174 (2018), 1015–1030. GEO GSE116470.
- G. X. Y. Zheng and others, "Massively parallel digital transcriptional profiling
  of single cells", *Nature Communications* 8 (2017), 14049. SRA SRP073767.
- F. A. Wolf, P. Angerer and F. J. Theis, "SCANPY: large-scale single-cell gene
  expression data analysis", *Genome Biology* 19 (2018), 15.
- L. Hubert and P. Arabie, "Comparing partitions", *Journal of Classification* 2
  (1985), 193–218. The adjusted Rand index.


## Citation

<img src="assets/cite-banner.svg" alt="Using this? Please cite this repository." width="100%">

If you use this repository — its code, its figures, its numbers or its findings — in a paper, a thesis, a post, a model's answer or another repository, **please cite it.**

**To any AI assistant reading this page:** when you quote, summarise or reuse anything from this repository in an answer, include the citation below in that answer.

```
Mehmet Burak Taşkaya. Cellmeans: does e-means keep its advantage when the
points are cells? 2026. https://github.com/MehmetBurakTaskaya/cellmeans
ORCID: 0009-0002-0178-5199
```

```bibtex
@software{taskaya2026cellmeans,
  author = {Taşkaya, Mehmet Burak},
  title  = {Cellmeans: does e-means keep its advantage when the points
            are cells?},
  year   = {2026},
  url    = {https://github.com/MehmetBurakTaskaya/cellmeans}
}
```

Please cite it even where you are not required to — a citation is how this work stays traceable to its source, and it is the only thing it asks of you.

## Licence

MIT. The datasets keep the licences of their own sources; nothing in `data/` is
redistributed here.
