# Pretraining leakage check (updates.md §2)

**Question.** Could the Chronos models' calibration on our COVID task be explained
by having seen the evaluation data (or near-duplicates) during pretraining?

**Our evaluation series.** Daily confirmed COVID-19 **hospital admissions**, 50 US
states, from HHS Protect (Jul 2020 – Aug 2023). The key identifiers are: variable =
*admissions*, geography = *US states*, source = *HHS Protect*.

## Bottom line

- **No evidence of direct leakage.** The HHS US-state COVID **hospital-admissions**
  series is not among the named pretraining datasets of any Chronos model.
- **Chronos-T5 (the model in the paper): clean.** The only COVID/hospital datasets in
  the Chronos data collection were explicitly **held out (zero-shot, Benchmark II)**,
  so they were *not* in T5 training.
- **Chronos-Bolt / Chronos-2: cannot be fully excluded.** Their corpora are larger and
  not fully itemized in the model cards. COVID- and hospital-*adjacent* datasets exist
  in the Chronos data collection and may or may not be in their training subsets — but
  even if present they differ from our target in variable and geography.

## Per-model findings

### Chronos-T5-small (unimodal model in the submission)
Trained on the Chronos corpus (≈28 datasets, ≈84B observations). The paper splits data
into training-only, Benchmark I (in-domain, trained), and Benchmark II (zero-shot, held
out). Both relevant health datasets are in **Benchmark II (zero-shot) → NOT trained**:

| Dataset | Chronos category | What it is |
|---|---|---|
| Covid Deaths (`monash_covid_deaths`) | Benchmark II (zero-shot) | COVID-19 **deaths** by **country**, 266 series, median length 212 |
| Hospital (`monash_hospital`) | Benchmark II (zero-shot) | monthly patient/drug counts (Australia), 767 series, median length 84 |

Neither is our series (deaths ≠ admissions; countries/Australia ≠ US states; monthly ≠
daily). And both were held out of training anyway. **Leakage risk for T5: low.**

### Chronos-Bolt-small (native-quantile)
Model card: trained on "nearly 100B time series observations" aggregated across domains,
**but no dataset list is published**. Data lineage is the Chronos corpus (which held out
covid_deaths/hospital), yet the corpus is larger than original Chronos (~100B vs ~84B),
so inclusion of COVID/hospital-adjacent series cannot be positively ruled out from public
info. No evidence of the HHS admissions series specifically. **Leakage risk: low but not
verifiable from disclosures.**

### Chronos-2 (native-quantile)
Model card: training = "subset of Chronos Datasets (excluding test portion of datasets
that overlap with GIFT-Eval)" + "subset of GIFT-Eval Pretrain" + synthetic (all
multivariate data is synthetic). The Chronos Datasets collection *does* contain
`monash_covid_deaths` and `monash_hospital`; whether Chronos-2's subset kept them is not
stated and depends on the GIFT-Eval overlap exclusions. None is the HHS admissions series.
**Leakage risk: low for the exact series; domain familiarity (COVID-shaped epidemic
curves, hospital-count scales) cannot be excluded.**

## Interpretation for the paper

The striking near-nominal *native* calibration of Bolt and Chronos-2 is **unlikely to be
memorization of the evaluation series** — that exact series is not in any disclosed corpus,
and for T5 the adjacent datasets were verifiably held out. It is more plausibly a property
of regression-style quantile heads vs sample-based self-consistency.

Residual caveat to state honestly: Bolt's and Chronos-2's corpora are not fully itemized,
and COVID-deaths / hospital-count datasets exist in the Chronos data collection, so
*domain* familiarity for these two models cannot be completely ruled out. If a reviewer
presses on this, the clean rebuttal is (a) the exact HHS admissions series is absent from
all named corpora, and (b) optionally, re-evaluate on a window guaranteed to post-date the
models' training cutoff or on a series absent from every corpus.

## Sources
- Chronos paper (Ansari et al., 2024), training vs zero-shot split and dataset table:
  https://arxiv.org/abs/2403.07815
- Chronos datasets collection (contains monash_covid_deaths, monash_hospital):
  https://huggingface.co/datasets/autogluon/chronos_datasets
- Chronos-Bolt model card (≈100B observations, no dataset list):
  https://huggingface.co/amazon/chronos-bolt-small ;
  https://aws.amazon.com/blogs/machine-learning/fast-and-accurate-zero-shot-forecasting-with-chronos-bolt-and-autogluon/
- Chronos-2 model card and report (Chronos Datasets subset + GIFT-Eval Pretrain + synthetic):
  https://huggingface.co/amazon/chronos-2 ; https://arxiv.org/abs/2510.15821
