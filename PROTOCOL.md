# Protocol

Written on 26 December 2026, before any forecast was scored. Counts of past silences had already
been looked at in order to choose the 24-month definition. No model had been fitted.

## Question
Which countries that still supply trade statistics to the United Nations are about to stop?

## Source
UN Comtrade data-availability records (`getDA`), monthly and annual merchandise trade, HS
classification. Each record gives reporter, period covered, and the date the dataset was first released.

## Countries
UN member states and the State of Palestine. Territories and groups are left out. Members that share
another state's customs reporting or have never reported are listed separately and are not scored.

## Measures
- Data age at a month end: months from the end of the latest period covered by any monthly or annual
  dataset released by then, to that month end.
- Silent: data age of 24 months or more. Nothing from the past two years is available.
- Event: a country that is not silent becomes silent at any month end in the next 12 months.

## Predictors, each using only releases dated on or before the forecast month
1. Data age.
2. Data age minus the country's own average age in the same calendar month over the previous three years.
3. Share of the previous 60 months spent silent.
4. Share of the last 12 months covered by monthly data at the forecast date.
5. Calendar month (sine and cosine).

## Models compared
- A. Base rate.
- B. Data age and calendar month only. This is the rule a careful observer would already use.
- C. Logistic regression on all predictors, ridge penalty 1.0 on standardised predictors.

C is the index. It is called useful only if it beats B.

## Implementation details fixed before scoring
Forecast months for training start in December 2007, when five years of release history exist. Countries
enter once they have at least one release. The published month is always the latest completed month.

## Test
Forecast months December 2015 to November 2025, refitted every December, training only on forecast
months whose 12-month outcome was already known. Main measures: area under the ROC curve, average
precision, Brier score. Uncertainty: 1,000 bootstrap draws of countries for the difference between C
and B. Results are reported whatever they show.

## Warning levels
High: probability of at least 0.50. Elevated: 0.20 to 0.50. Low: below 0.20.

## Robustness
Repeat with silence defined as 30 and 36 months, and with first tests from December 2019 only.
