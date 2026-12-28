# User relevance survey

- Raters needed: **10** (for example, students).
- Items per rater: **15** answers, balanced across categories: {'contract': 3, 'criminal': 3, 'family': 3, 'employment': 2, 'property': 2, 'other': 2}.
- Each rater reads `survey_items.csv` and rates every item from 1 (not relevant / wrong) to 5 (very relevant / correct).
- Copy `responses_template.csv` to `responses.csv` and fill the `rating` column for each row. Comments are optional.
- Target: more than 70% of ratings are 4 or 5.
- Then run: `python eval/survey_analysis.py` to get `eval/survey/results.json`.
- Results are marked **pending** until `responses.csv` has ratings.

Item categories: contract=3, criminal=3, employment=2, family=3, other=2, property=2
