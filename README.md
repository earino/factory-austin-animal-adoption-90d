---
license: other
license_name: upstream-terms-preserved
license_link: LICENSE.md
task_categories:
- tabular-classification
configs:
- config_name: default
  data_files:
  - split: train
    path: extract/public/train.csv
  - split: validation
    path: extract/public/eval.csv
  - split: test
    path: extract/private/holdout.csv
---

<!-- dataset-factory:links -->
**Dataset Factory · v-eb8c4a5d01416b7a**

[Dataset website](https://earino.github.io/factory-austin-animal-adoption-90d/versions/v-eb8c4a5d01416b7a/) · [GitHub release](https://github.com/earino/factory-austin-animal-adoption-90d/releases/tag/v-eb8c4a5d01416b7a) · [Hugging Face](https://huggingface.co/datasets/earino/factory-austin-animal-adoption-90d/tree/v-eb8c4a5d01416b7a) · [Catalogue](https://earino.github.io/dataset-factory-site/)

Artifact: e795a320c3755af07232a00a48ec11a4bf338fc3aa0fb97ba880720690296cf1
<!-- /dataset-factory:links -->

# Will an animal admitted to the Austin Animal Center be adopted within 90 days? Forward placement prediction from intake-time attributes

At intake, will this dog or cat be adopted within 90 days rather than leave by transfer, return to owner, euthanasia, death, or another outcome?

Derived from City of Austin, Texas - Austin Animal Services (data.austintexas.gov). This is not its official product.

Prediction time: At the intake timestamp, after the animal is registered and its intake attributes are recorded, before any placement or outcome decision.

Evaluation scope: `retrospective_research`. Public validation is development data. The downloadable labeled holdout is public; it is not cryptographically sealed. No final holdout benchmark score is claimed.

## Measured baseline

The existing runner was used unchanged on public validation. See `evaluation.json` for rows, controls, per-year results and limitations.

```json
{
  "full_model": {
    "auc": 0.7647418050091035,
    "brier": 0.19603620069930236
  },
  "majority_prior": {
    "auc": 0.5,
    "brier": 0.2531341117875155
  },
  "calendar_identity": {
    "auc": 0.5064724267893598,
    "brier": 0.2531209215582345
  }
}
```

## Limitations

- Single municipal shelter in Austin, Texas; not nationally representative and not a random sample of U.S. shelter animals.
- Archived historical extract covering 2013-10-01 to 2025-05-05 and marked Historical (Not Updated); this is a retrospective snapshot, not proof that the same fields were available operationally at each historical intake.
- Outcome records depend on shelter data entry; animals still in care at the cutoff or with missing outcome records can be misclassified as negatives.
- The first-intake restriction discards repeat intakes, and returned animals may differ systematically from first-time intakes.
- Breed, color, and age are free text; age parsing and breed/color grouping introduce analyst judgment.
- Adoption is one of several live outcomes; transfer to rescue and return to owner are treated as negatives, which may conflate adoption demand with shelter placement policy.
- The City's public-domain statement is a municipal designation, not the federal 17 U.S.C. Section 105 basis; the City disclaims warranty and does not independently clear third-party rights.
- No independent audit of field completeness or coding consistency is provided.
- No full-row availability ledger or operational publication schedule was supplied; feature availability at each historical intake is assumed and training_label_timing is unverified.
- Outcome types outside the publisher-evidenced set cause a build failure rather than being labeled negative.
- Unrecognized intake_type and intake_condition values are grouped as Other and counted; this is an analyst grouping, not a publisher category.
- The 2025-05-05 extract cutoff is treated as inclusive through the end of that day so eligible 2025-02-04 intakes have a complete 90-day window.
- No uncertainty interval; observed differences do not establish universal headroom

## Loading and reproduction

Verify all downloaded files with `verify_dataset.py`. CSV splits live under `extract/`; `meta.json` declares the target and identifiers. `MANIFEST.json` binds data, source snapshot, code and measured evidence.

To reconstruct without network source drift, extract `source-snapshot.tar.gz` into a new cache directory, install `reproduction/requirements.txt` in an isolated Python environment, then run `python reproduction/dataset_run.py --output NEW_EMPTY_DIRECTORY --source-cache CACHE_DIRECTORY`. Compare the qualification artifact digest with this manifest. This performs full validation and baseline evaluation and may need worker resources.

See `LICENSE.md` for source terms and preserved attribution.
