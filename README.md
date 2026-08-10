# Prop Tier Board

A dark, auto-refreshing dashboard for your NFL player-prop confidence tiers.

## What's in here

```
app.py                        the dashboard (the whole thing)
requirements.txt              what it needs to run
data/                         the CSVs the board reads (sample 2025 data included)
EXPORT_BOX_for_colab.py       paste into Colab to regenerate the CSVs from your model
.github/workflows/refresh.yml scheduled auto-refresh (dormant until September)
```

## See it right now (2 minutes)

```bash
pip install streamlit pandas
streamlit run app.py
```

A browser tab opens with the board, already populated with your real 2025
numbers. Four tabs (one per stat), plus a Conflicts tab.

## Put it online, free, permanent URL

1. Make a free GitHub account, create a repo, upload this whole folder.
2. Go to **share.streamlit.io**, sign in with GitHub, pick your repo and `app.py`.
3. You get a public link. Every time you push new data, the site updates itself.

## Updating the data

**Now:** run the `EXPORT_BOX_for_colab.py` code in your notebook (after the
parlay engine box). It writes 5 CSVs and downloads them as a zip. Drop them in
`data/`, push to GitHub, the site refreshes.

**September (hands-off):** move your model into `refresh_model.py`, uncomment the
`schedule` block in `.github/workflows/refresh.yml`, and GitHub reruns the model
on a timer and commits fresh CSVs automatically. You never touch it.

## The refresh, in plain terms

- **The page** re-pulls its CSVs every 60 minutes on its own (change
  `REFRESH_MINUTES` in `app.py`).
- **The data** behind those CSVs refreshes when your model reruns — manually now,
  on a schedule in September.

Right now nothing visibly changes on refresh because the underlying data is
static 2025. That's expected. The plumbing is done, so when live 2026 numbers
start flowing, the board comes alive with no code changes.
