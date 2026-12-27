# Statistical Silence Watch

A monthly early warning of countries whose trade statistics are about to go silent at the United Nations.

A country is **silent** when the UN Comtrade database holds nothing from it for the past 24 months.
At 30 November 2026, 38 UN members were silent, and 19 more were due to become silent on 31 December 2026
unless new figures arrived.

Authors: Raul Villamarin Rodriguez and Hemachandran K, Woxsen University.
Prepared with the help of Claude, an AI system.

## What is here

| Path | Content |
|---|---|
| `docs/index.html` | The public page. It works on its own in any browser. |
| `data/latest.csv` | Status of every country this month |
| `data/history.csv` | Data age of every country, every month since January 2003 |
| `data/forecast_log.csv` | Each month's published status. Past rows are never changed. |
| `data/test_results.json` | Full test results |
| `data/countries.csv` | Country list and population |
| `PROTOCOL.md` | The method, written before any forecast was scored |
| `src/ssw.py`, `src/page.html` | All the code |
| `tests/` | Checks on the real records |

`age` and `data_age_months` count months from the end of the latest period covered. `silent_from` is the month
the current silence began or, for other countries, the month it will begin if nothing arrives. `monthly` is
the number of the last 12 months covered by monthly files.

## Run it

    pip install -r requirements.txt
    python src/ssw.py fetch
    python -m unittest discover tests
    python src/ssw.py build

`.github/workflows/monthly.yml` does this on the 3rd of every month and updates the page.

## Test results

Forecasts for December 2015 to November 2025, each made only with releases dated before it: 16,556
country-months, 174 countries, 2,109 followed by silence within 12 months.

| | Area under ROC curve | Average precision | Brier score |
|---|---|---|---|
| Data age and calendar month (published rule) | 0.922 | 0.606 | 0.0720 |
| All predictors | 0.924 | 0.618 | 0.0713 |
| Base rate | 0.416 | 0.112 | 0.1115 |

The protocol named the larger model as the index, on condition that it beat the simple rule. In the main test it
did not do so clearly: the 95% interval for the gain in area under the curve is -0.001 to 0.006. In two of the
three robustness checks the interval for that measure lay just above zero (gains of 0.001 and 0.005), while
average precision and Brier score never separated the two. The simple rule is therefore the one published.

| Level under the published rule | Forecasts | Followed by silence |
|---|---|---|
| High | 1,228 | 65% |
| Elevated | 2,934 | 33% |
| Low | 12,394 | 3% |

The rule is somewhat overconfident at the top: High forecasts averaged a probability of 74% against 65% observed.
Three months before a silence, all 178 cases were rated High. Six months before, all were Elevated or High but
only 9 were High. Twelve months before, only 4 of 153 were above Low.

## Limits

- Silent means silent at the UN. It is not evidence that a government is hiding data, and it does not mean the
  country publishes nothing at home.
- Only merchandise trade is covered.
- Past ages are rebuilt from the first-release dates shown today. Files later replaced or withdrawn may have lost
  their original date. About 10% of annual files since 2012 carry a later date than the following year's file,
  either because they were filed late or because they were re-released. Past silence may be overstated.
- Counts jump every December, when a missing calendar year turns two years old. Compare the same month across years.
- Population figures are for 2025.

## Data terms

Source: UN Comtrade, public data-availability service. The UN restricts redistribution of Comtrade data. Its help
pages allow new indicators and indices calculated from it, with the source named. This repository therefore
contains only calculated measures; the raw records are downloaded at run time and are not stored here. Questions
about terms go to comtrade@un.org. Population: World Bank, through the `datasets/population` repository. Country
names and regions: `mledoze/countries` (ODbL).

This work is not a product of the United Nations and is not endorsed by it.

Code: MIT licence. Calculated data: CC BY 4.0. Please cite as:
Villamarin Rodriguez, R. and Hemachandran K (2026). Statistical Silence Watch. Woxsen University.
