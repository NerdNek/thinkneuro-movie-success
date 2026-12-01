# 🎬 It's the package, not the plot

### Evaluating studio branding with actor recognition vs intrinsic content to predict movie success

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NerdNek/thinkneuro-movie-success/blob/main/notebooks/ThinkNeuro_Movie_Success_Poster.ipynb)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Model: LightGBM](https://img.shields.io/badge/model-LightGBM-green)
![Data: TMDB 5000](https://img.shields.io/badge/data-TMDB%205000-orange)

**Authors:** Aadhav Ramesh · Aaron Kao · Akshaya Savitala · Gaurav Pandey · Michael Zelaya · Anthony Polis
**Program:** ThinkNeuro · Machine Learning: Media, Movies & Sports · ePoster

---

## 📌 TL;DR

- **Question:** Before a movie comes out, what tells you more about how much money it will make: its *packaging* (budget, studio, stars, director, franchise) or its *content* (genre, runtime, release month, story)?
- **Answer:** The packaging, by a wide margin. On 642 movies released from late 2011 to 2016 that the model had never seen, packaging explained **47%** of the differences in box office, while content explained **29%**. The gap is statistically clear.
- **Budget is the biggest single signal (52% of the model's reasoning), then branding (27%), then content (22%).**
- **Same budget, different packaging:** at a fixed $40M budget, giving a film a big studio, a franchise and an experienced cast raised the model's forecast **2.2× to 5.2×**. Swapping the story barely changed it.
- **Honest caveats:** these are patterns a model found in historical data, not proof that hiring a star *causes* more ticket sales.

---

## Contents

1. [The question, explained like you would to a friend](#-the-question-explained-like-you-would-to-a-friend)
2. [Glossary in everyday words](#-glossary-in-everyday-words)
3. [The data](#-the-data)
4. [How the study works (with diagrams)](#-how-the-study-works)
5. [Results, chart by chart](#-results-chart-by-chart)
6. [How sure are we?](#-how-sure-are-we)
7. [Limitations and future work](#-limitations-and-future-work)
8. [Run it yourself](#-run-it-yourself)
9. [What's in this repository](#-whats-in-this-repository)
10. [References](#-references)

---

## 💬 The question, explained like you would to a friend

Studios spend huge amounts of money *before* anyone has seen a movie: famous actors, a well-known director, a big studio logo on the poster, and sequels to things people already love. The bet is that this "package" sells tickets.

But a movie is also a story. It has a genre, a length, a release date and a plot. Maybe a good horror premise in October matters more than who is in it?

We asked a computer model to predict box office **using only things you would know before release**, and we gave it two separate sets of clues:

| | 📦 **Packaging** (extrinsic) | 🎞️ **Content** (intrinsic) |
|---|---|---|
| **What it means** | The business wrapping around the film | The film itself |
| **Examples** | Production budget · studio (Disney, Warner Bros., Universal…) · how successful the top 3 actors' earlier films were · the director's track record · whether it's a sequel or franchise entry | Genre (horror, comedy, sci-fi…) · runtime · release month (summer, holidays) · original language · what the plot summary and keywords are about |
| **Everyday analogy** | The brand, the price tag and the celebrity endorsement | The actual product |

Then we compared which set of clues predicts better, and looked inside the model to see which clues it relied on most.

---

## 📖 Glossary in everyday words

> **R² ("R-squared")**: How much of the up-and-down in box office the model explains, from 0 (no better than guessing the average) to 1 (perfect). An R² of 0.47 means the model accounts for about 47% of the differences between movies.
>
> **AUC**: For a yes/no question ("will this film earn at least 2× its budget?"), the chance the model ranks a real hit above a real flop. 0.5 is a coin flip; 1.0 is perfect.
>
> **SHAP**: A method that splits each prediction into "credit" for each clue, like splitting a restaurant bill fairly among friends. Adding up the credit by group tells us how much the model leaned on budget, branding or content.
>
> **Leakage**: Accidentally letting the model peek at the answer. For example, a movie's online rating only exists *after* people watched it, so using it to "predict" box office is cheating.
>
> **Bootstrap**: Re-drawing the test movies at random thousands of times and redoing the math each time, to see how much a result wobbles. It gives a range (a "95% confidence interval") and a p-value.
>
> **p-value**: Roughly, how surprising a difference would be if there were really no difference. Below 0.05 is the usual bar for "statistically significant."
>
> **CPI (inflation adjustment)**: A $10M movie in 1977 is not the same as $10M in 2016. We converted every dollar to 2016 dollars using the official U.S. Consumer Price Index.
>
> **LightGBM**: A popular, fast machine-learning method that builds many small decision trees and combines them. It works well on spreadsheet-style data like this.

---

## 🗂️ The data

**Source:** the [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) on Kaggle: two spreadsheets (`tmdb_5000_movies.csv` and `tmdb_5000_credits.csv`) built from [The Movie Database](https://www.themoviedb.org/), a large community-maintained film database.

**What's in it:** 4,803 movies with budget, worldwide revenue, release date, genres, keywords, plot summary, runtime, language, production companies, and full cast and crew lists.

**Why it's a reasonable source:** it's public, widely used, and has the cast/crew detail needed to build "track record" features. We checked that our copy is **byte-for-byte identical** to three independently uploaded copies of the same dataset, and spot-checked famous films (for example, *Avatar*: $237M budget, $2.79B revenue; *Titanic*: $200M, $1.85B).

**How we cleaned it:**

```mermaid
flowchart LR
    A["4,803 movies<br/>(raw TMDB 5000)"] --> B["4,802<br/>have a release date"]
    B --> C["4,794<br/>actually released"]
    C --> D["3,210 movies<br/>budget and revenue both ≥ $1,000"]
    D --> E["All dollars converted<br/>to 2016 dollars (CPI)"]
```

- TMDB stores "unknown" money as 0 or a placeholder like $1, so films without a real budget **and** revenue were dropped. That leaves **3,210 films from 1916 to 2016**.
- Dollars were adjusted to 2016 dollars with the U.S. Bureau of Labor Statistics CPI-U index (FRED series `CPIAUCSL`, annual averages; historical BLS CPI-U averages for 1913–1946). We checked every year from 1947 to 2016 against the Federal Reserve's official series; they match exactly.
- A **"hit"** means the film's nominal (not inflation-adjusted) revenue was at least **2× its nominal production budget** (`revenue >= 2 × budget`). It is a fixed rule, not a threshold tuned on the training films. About 56% of films in the sample clear that bar.

---

## ⚙️ How the study works

### 1. The pipeline at a glance

```mermaid
flowchart TD
    A["📥 TMDB 5000 data<br/>movies + credits"] --> B["🧹 Cleaning<br/>3,210 films, 2016 dollars"]
    B --> C["📦 Packaging features<br/>budget, studio, cast and<br/>director track record, franchise"]
    B --> D["🎞️ Content features<br/>genre, runtime, month,<br/>language, plot and keywords"]
    C --> E["⏳ Time split<br/>train: before Nov 6, 2011 (2,568 films)<br/>test: Nov 2011 to 2016 (642 films)"]
    D --> E
    E --> F["🤖 Models (LightGBM)<br/>budget only · packaging only ·<br/>content only · both"]
    F --> G["📊 Evaluation<br/>R², AUC, bootstrap tests"]
    F --> H["🔍 Explanation<br/>SHAP credit by group"]
    G --> I["💡 Findings"]
    H --> I
```

### 2. "Only look at the past": how we avoid cheating

A model that predicts the future must only use information that existed at the time. We enforce this in two ways:

1. **Track records only count earlier films.** When we score an actor's star power for a 2012 movie, we only count that actor's films released *before* that movie's release date. Movies released the same day can't see each other.
2. **We train on the past and test on the future.** The model learns from films before November 6, 2011, and is graded on films released after, just like a studio forecasting next year's slate.

```mermaid
timeline
    title Each film only sees what came before it
    1916 to Nov 2011 : Training films (2,568)
                     : Actor and director track records built only from earlier releases
    Nov 6, 2011 : Cutoff date
    Nov 2011 to 2016 : Test films (642)
                     : Model never saw these during training
    After release : Ratings, vote counts, popularity
                  : Excluded (they would leak the answer)
```

Online ratings, vote counts and TMDB "popularity" only exist after audiences respond, so they are **left out of every main model**. We ran one separate, clearly labeled model with them added, purely to show how much they would inflate the scores (see [How sure are we?](#-how-sure-are-we)).

### 3. The clues the model gets

```mermaid
flowchart LR
    ALL["All pre-release clues<br/>(90 features)"] --> BUD["💰 Budget<br/>1 feature<br/>production budget, 2016 $"]
    ALL --> BR["🏷️ Branding<br/>26 features"]
    ALL --> CO["🎞️ Content<br/>63 features"]
    BR --> BR1["Cast track record<br/>top-3 actors' earlier films and earnings"]
    BR --> BR2["Director track record<br/>earlier films, earnings, hit rate"]
    BR --> BR3["Studio<br/>Disney, Warner, Universal, Fox, Sony…"]
    BR --> BR4["Franchise<br/>sequel keywords, earlier related titles"]
    CO --> CO1["Genre<br/>19 genre flags"]
    CO --> CO2["Runtime, release month,<br/>summer and holiday flags, language"]
    CO --> CO3["Plot summary and keywords<br/>turned into numbers (TF-IDF + SVD)"]
```

"Packaging" (extrinsic) = **Budget + Branding**. "Content" (intrinsic) = everything in the content group.

---

## 📊 Results, chart by chart

> All numbers below come from the test films (released Nov 2011 to 2016) that the model never saw while learning. Dollar amounts are in 2016 dollars.

### What we're predicting

![Distribution of box office and hit rate by decade](reports/figures/fig01_distribution.png)

**What this shows:** *Left:* box office is extremely uneven. Most films earn tens of millions, a few earn billions, and some earn almost nothing (that's why we predict the logarithm of revenue, which squashes those extremes). *Right:* the share of films earning at least 2× their budget by decade. Older films in this dataset look like hits more often, partly because the old films that got recorded tend to be the famous successes.

### Finding 1: Packaging predicts box office much better than content

![Model comparison with paired bootstrap tests](reports/figures/figB_model_comparison_paired.png)

**What this shows:** each bar is how well a model predicts revenue on the unseen test films (higher is better).

| Model uses… | R² (share of box-office differences explained) |
|---|---|
| Budget only | 0.42 |
| Content only (intrinsic) | 0.29 |
| Packaging only (extrinsic: budget + branding) | **0.47** |
| Packaging + content together | 0.51 |

- Packaging beats content by **0.18 R²** (95% bootstrap range 0.11 to 0.24, p < 0.001). That is a clear, reliable gap.
- Adding content on top of packaging nudged R² from 0.47 to 0.51, but that gain is **not statistically reliable**: its bootstrap range crosses zero (ΔR² +0.03, 95% range −0.01 to +0.08, p = 0.13). So we do **not** claim that "combining is best."

### Finding 2: Inside the model, budget leads, then branding, then content

![Group-level SHAP share](reports/figures/figA_group_shap_share_corrected.png)

**What this shows:** we used SHAP to split every prediction into credit for budget, branding and content, then averaged over the test films.

- 💰 **Budget: 52%** · 🏷️ **Branding: 27%** · 🎞️ **Content: 22%**
- Even though content has the most clues (63 of them), together they carry the least weight.
- *Method note:* a group's share is the mean, across test films, of the absolute value of that group's summed SHAP contribution, divided by the total of those three values. Adding up each group's credit first means a group doesn't get extra credit just for having more columns.

![Top individual features by SHAP](reports/figures/fig04_shap_importance.png)

**What this shows:** the individual clues the model leaned on most. Budget is far ahead. Next is how many major studios backed the film, then runtime and a few plot/keyword "topics" (these topics are mathematical patterns in the text, not themes a person labeled). *Note:* this chart ranks single clues. It is not the group total, so don't add the bars up to compare groups; use the chart above for that.

### Finding 3: Same budget, different packaging → very different forecast

![Packaging vs content at a fixed $40M budget](reports/figures/figC_packaging_vs_content_40M.png)

**What this shows:** a "what if" experiment with two made-up movies, both with a **$40M budget**:

| | No-name packaging *(first-time cast and director, independent, not a franchise)* | Star packaging *(Disney, franchise entry, cast with a strong track record)* |
|---|---|---|
| **Horror story** | $57M | $126M (**2.2×**) |
| **Action/sci-fi story** | $54M | $282M (**5.2×**) |

With no-name packaging, swapping the *story* barely moves the forecast ($57M vs $54M, about 5%). That small story effect only holds for no-name packaging: with star packaging, the same story swap moves the forecast from $126M to $282M. Swapping the *packaging* moves it a lot either way. ⚠️ This shows how the **model** reacts. It is not proof that adding Disney's logo to a real film would earn that much.

### Finding 4: Branding is what helps predict *hits*

![ROC curves for hit prediction](reports/figures/fig03_roc.png)

**What this shows:** how well each model ranks hits (earning ≥ 2× budget) above flops. The diagonal line is a coin flip; curves bowing toward the top-left are better.

- **Budget alone barely beats a coin flip (AUC 0.53).** A bigger budget means bigger revenue, but also a higher bar to double it.
- Packaging reaches **AUC 0.68** and content **0.62**. Removing just the branding clues from the full model drops AUC by about **0.07** (p < 0.001), so branding is what separates hits from flops.
- The dashed pink curve (AUC 0.83) is the **cheating** model that also sees ratings and popularity. It is shown only to prove how much those after-release signals would inflate results.

### Finding 5: Branding didn't become more important in the "franchise era"

![Branding share by era](reports/figures/figD_branding_share_by_era.png)

**What this shows:** branding's share of the model's credit for films from each era. With all the talk of sequels and cinematic universes, you might expect branding to matter more recently. It doesn't: **about 31% in the 1980s vs about 26% in 2010–2016**. We read this as "no evidence of a rise," not as a precise decline, because 1980s films have shorter recorded track records in this dataset.

### How much is branding "worth" in the model?

![Brand premium counterfactual](reports/figures/fig06_brand_premium.png)

**What this shows:** for each test film we asked the model: "Keep the budget and story, but pretend the cast and director are newcomers, there's no major studio, and it isn't a franchise. What's the new forecast?"

- For the **typical (median) film, branding accounts for about $17–19M** of predicted revenue.
- The average is higher (about $48M) because a handful of blockbusters have huge gaps. Half of the total comes from the top 10% of films (right panel).
- ⚠️ This is a comparison against a "complete unknown" baseline inside the model. It is **not** the causal dollar value of hiring a star, and compared with *typical* branding the difference is small.

### Where the model gets it wrong

![Largest misses](reports/figures/fig08_miss_analysis.png)

**What this shows:** each dot is a test film: actual revenue (left to right) vs predicted (bottom to top). Dots on the diagonal line are perfect predictions.

- 🟠 **Over-predicted** (e.g., *Foodfight!*, *The Adventurer: The Curse of the Midas Box*): films with real budgets that earned almost nothing, often because of a tiny or troubled release. The packaging said "hit"; the box office said otherwise.
- 🔵 **Under-predicted** (e.g., *A Haunted House*, *Unfriended*, *The Iron Lady*): cheap or modestly packaged films that broke out. These are exactly the cases packaging can't explain.

> **Charts we deliberately don't feature:** `fig05_group_share.png`, `fig07_temporal_share.png` and `fig09_hypothetical.png` are still generated by the pipeline. The group-share figure is replaced here by the cleaner `figA`. The era chart's 1980s and 1990s models fit poorly, so we use the cross-fitted `figD` instead. The $613M vs $21M "indie vs Disney" comparison mixes in a 90× budget difference, so the fair version is `figC`.

---

## ✅ How sure are we?

We tried hard to break our own result.

| Check | What we did | What happened |
|---|---|---|
| **Data is real** | Compared our CSV files with 3 independently uploaded copies; spot-checked famous films | Byte-for-byte identical ✅ |
| **Inflation math** | Compared our CPI table with the Federal Reserve (FRED) series | Exact match for 1947–2016 ✅ |
| **Reproducible** | Re-ran the whole pipeline from scratch | Every number matched to 3 decimals ✅ |
| **No peeking (leakage)** | Unit tests check that track records only use earlier films and that ratings/popularity are excluded | All tests pass ✅ |
| **Shuffle test** | Scrambled the box-office answers before training | R² ≈ 0 (as expected when there's nothing real to learn) ✅ |
| **Cheating model, for contrast** | Added after-release ratings and popularity | R² jumps to 0.65 and AUC to 0.83, proving why these must be excluded ✅ |
| **Significance** | Paired bootstrap, 2,000 re-draws of the test films | Packaging > content: +0.18 R², p < 0.001 ✅ · Packaging + content > packaging: not significant ⚠️ |
| **Robustness: 14 variations** | 5 random seeds, 4 different cutoff dates (2009, 2010, 2013, 2014), stricter money filters (≥ $100k, ≥ $1M, removing extreme return ratios), and random 5-fold cross-validation | Packaging beat content **every single time** ✅ |

![Robustness across 14 checks](reports/figures/figE_robustness.png)

**What this shows:** each row is a different way of running the study. Blue (packaging) is always well to the right of orange (content). Green (both) sits close to blue, which is why we don't claim combining clearly helps.

**Solid claims:** packaging predicts box office better than content · budget is the biggest single signal · branding is what helps rank hits · no sign that branding grew in importance after 2010.

**Claims we avoid:** that content adds a reliable boost on top of packaging · that stars or studios *cause* the dollar amounts shown · anything based on after-release ratings.

---

## ⚠️ Limitations and future work

**Limitations**

- **Correlation, not causation.** Studios give bigger budgets and bigger stars to projects they already believe in, so the model can't separate "the star caused the money" from "the money followed a project everyone expected to win."
- **Not every movie ever made.** TMDB 5000 leans toward well-known, mostly U.S. studio films from the 1990s onward. Small films with no reported budget drop out.
- **Track records are limited to this dataset.** An actor's films that aren't in the 5,000 don't count toward their star power, which undercounts some careers (especially before 1980).
- **Budget is only production cost.** Marketing spending, often as large as the budget, isn't in the data, and the "2× budget" hit rule ignores it.
- **Franchise detection is approximate.** The dataset has no "collection" field, so sequels are detected from keywords and earlier titles. The first film in a series isn't flagged.
- **Some revenue figures are odd.** A few films report tiny revenues (limited releases or domestic-only numbers); our results hold when those are filtered out.
- **Plot "topics" aren't human-readable.** The text features capture patterns in word use, not labeled themes.

**Future work**

- Add marketing spend, trailer views, and social-media buzz measured *before* release.
- Build star power from complete filmographies (e.g., the full TMDB API) with the same "only earlier films" rule.
- Use a proper franchise/collection graph.
- Try causal methods (e.g., comparing near-identical films that differ only in studio or cast) to move beyond correlation.
- Predict profit after estimated marketing costs instead of a simple 2× rule.

---

## 🛠️ Run it yourself

### Option A: Google Colab (no install)

Click the **Open in Colab** badge at the top. The notebook is self-contained: it installs packages, downloads the two TMDB CSVs (or lets you upload them), runs the full study, and saves every chart at 300 dpi. Use *Runtime → Run all*.

### Option B: on your computer

Tested with Python 3.12.

```bash
git clone https://github.com/NerdNek/thinkneuro-movie-success.git
cd thinkneuro-movie-success
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

make test   # leakage unit tests (no data needed)
make all    # downloads data if needed, runs everything (~1–3 minutes)
make app    # optional: interactive Streamlit demo
```

On a Mac, if LightGBM fails to import, run `brew install libomp` once and retry.

**Data:** the CSVs are not stored in this repo. `make all` (or `python -m src.download`) looks for them in `data/raw/`, then tries the Kaggle API (if you have `~/.kaggle/kaggle.json`), then public mirrors of the same files. You can also download them from [Kaggle](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) and drop both into `data/raw/`.

**Outputs:** `make all` rewrites `reports/results.md` (all numbers in detail), `reports/metrics.json`, `reports/predictions_test.csv`, and `reports/figures/fig01`–`fig09`. The random seed is fixed at 42, so reruns give the same numbers.

> The audit figures `figA`–`figE` come from the additional robustness and significance checks described above. They are saved in `reports/figures/` and are not regenerated by `make all`. `make all` does print the same paired-bootstrap tests and the corrected group SHAP shares.

### Fair-comparison experiments (poster numbers)

The six-bar chart and the p-values on the poster come from `experiments/fair_comparison/`. There, branding and content are each tested with and without budget. With the CSVs in `data/raw/`:

```bash
cd experiments/fair_comparison
python exp1_fair_comparison.py   # six feature sets, paired bootstrap tests, group SHAP -> results/exp1.json
python poster_figures.py         # -> figures/figB_fair_comparison.png
```

See [`experiments/fair_comparison/README.md`](experiments/fair_comparison/README.md) for the other scripts (robustness, eras, branding premium).

---

## 📁 What's in this repository

```
thinkneuro-movie-success/
├── README.md                  ← you are here
├── Makefile                   ← make all / make test / make app
├── requirements.txt           ← pinned Python packages
├── src/
│   ├── download.py            ← finds or downloads the TMDB CSVs
│   ├── cleaning.py            ← filtering to 3,210 films, inflation adjustment, hit label
│   ├── cpi.py                 ← inflation conversion (2016 dollars)
│   ├── data/cpi_u_annual.json ← CPI table (FRED / BLS)
│   ├── features.py            ← packaging and content features, "only earlier films" rules, time split
│   ├── modeling.py            ← LightGBM and linear models, bootstrap tests, cross-validation
│   ├── explain.py             ← SHAP credit by group
│   ├── analyses.py            ← brand premium, eras, misses, hypothetical films
│   ├── scenarios.py           ← made-up "what if" movies
│   ├── plotting.py            ← all figures
│   ├── reporting.py           ← writes results.md and metrics.json
│   └── run_all.py             ← runs the whole study
├── tests/test_leakage.py      ← checks that nothing from the future leaks in
├── notebooks/
│   ├── ThinkNeuro_Movie_Success_Poster.ipynb  ← full study, Colab-ready, poster structure
│   └── exploration.ipynb      ← first look at the raw data
├── app/streamlit_app.py       ← interactive "predict a movie" demo
├── reports/
│   ├── results.md             ← detailed numbers and draft poster text
│   ├── metrics.json           ← machine-readable results
│   ├── predictions_test.csv   ← model predictions for every test film
│   └── figures/               ← all charts (300 dpi)
├── figures/                   ← copies of the pipeline charts (plus fig00 from the exploration notebook)
├── poster_outline.md          ← suggested poster layout
└── data/raw/                  ← put the two TMDB CSVs here (not tracked by git)
```

---

## 📚 References

- The Movie Database (TMDB). *TMDB 5000 Movie Dataset*, Kaggle. https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30* (NeurIPS 2017).
- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems 30* (NeurIPS 2017).
- U.S. Bureau of Labor Statistics. Consumer Price Index for All Urban Consumers (CPI-U), all items, 1982–84 = 100; annual means of FRED series `CPIAUCSL`, Federal Reserve Bank of St. Louis, used to express all dollars in 2016 dollars. https://fred.stlouisfed.org/series/CPIAUCSL

---

*Made for the ThinkNeuro research symposium. The dataset is © its original creators and is used here for research and education. No license file is included in this repository yet, so please ask the authors before reusing the code.*
