# Pandas Analysis Assignment

Exploratory data analysis, vectorised feature engineering, groupby aggregations, validated merges, `SettingWithCopyWarning` handling, and performance benchmarking using **Python**, **pandas**, and **NumPy** on the UCI Adult / Census Income dataset.

## Dataset

Uses the classic `adult.data` file from the [UCI Adult / Census Income dataset](https://archive.ics.uci.edu/dataset/2/adult) (32,561 rows and 15 columns, including the income target, with `?` markers converted to `NaN`).

## Project Structure

- `analysis.py` — End-to-end script covering Parts A, B, C, and D.
- `written_answer.md` — Concise 150-word explanation of `loc` vs `iloc`.

## What It Covers

- **Part A — First Contact (EDA):** Inspects the dataset with `shape`, `info()`, `describe(include="all")`, missing-value counts (`isnull().sum()`), and `workclass` frequency counts, with brief interpretations for each.
- **Part B — Features, Aggregation, and Merge:** Builds `net_capital`, `age_group` (`np.where`), and `education_avg_hours` (`groupby().transform("mean")`) without row-wise `apply`; computes summary statistics of `hours_per_week` by `income` in one named `agg()` call; and merges a deduplicated `country_lookup` table with `validate="many_to_one"`.
- **Part C — `SettingWithCopyWarning`:** Demonstrates chained assignment on a filtered slice and shows both safe alternatives: assigning directly with `.loc` and making an explicit `.copy()`.
- **Part D — Performance Comparison:** Benchmarks row-wise `df.apply(..., axis=1)` against vectorised column subtraction (`capital_gain - capital_loss`), verifies identical results with `np.array_equal`, and prints actual timings for the machine running the script.

## Tech Stack

- Python 3
- pandas
- NumPy

## Setup & Run

Install dependencies:

```bash
python -m pip install pandas numpy
```

Run the analysis:

```bash
python analysis.py
```

On the first run, the script downloads `adult.data` from UCI and saves it beside `analysis.py`. If the download fails or you are offline, download `adult.data` from the [UCI Adult dataset page](https://archive.ics.uci.edu/dataset/2/adult) and place it in the project root.
