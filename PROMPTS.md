# Prompts Used With My AI Coding Assistant (Claude)

This assignment asked us to replicate the spirit of `dlmastery/data_science_examples`
using our own coding assistant and our own improvisation rather than copying the
reference repo's code. Below are the actual prompts I used with Claude to build this
portfolio, in order.

### Project 1 — Customer Segmentation
```
Build a customer segmentation data science project using K-Means clustering,
following the CRISP-DM framework. Use a realistic wholesale-customer spending
dataset (simulate one with 3 believable business archetypes if a real one isn't
available offline). Include an elbow + silhouette analysis to justify k, a PCA
visualization of the clusters, and a cluster profile heatmap of average spend
per category. Save plots and a JSON metrics summary to an outputs folder.
```

### Project 2 — Anomaly Detection
```
Build an anomaly/fraud detection project comparing Isolation Forest, One-Class
SVM, and Local Outlier Factor on transaction data (amount, hour, merchant risk,
transaction velocity). Simulate a realistic fraud vs normal distribution, report
precision/recall/F1 (and ROC-AUC for Isolation Forest) for each model, and
visualize the anomaly score distribution and a PCA comparison of each model's
flagged points.
```

### Project 3 — Time Series Forecasting
```
Build a time series forecasting project for daily retail demand with trend,
weekly seasonality, yearly seasonality, and a few promo spikes. Compare a naive
seasonal baseline, Holt-Winters exponential smoothing, and a gradient boosting
model with lag/rolling features. Report MAE/MAPE for each on a 60-day holdout
and plot the forecasts against actuals plus feature importance for the ML model.
```

### README / packaging
```
Write a comprehensive README.md tying all three projects together, explaining
the CRISP-DM stage each script covers, how to run each one, and what each output
plot shows. Leave a clearly marked placeholder section for a YouTube walkthrough
link that I'll add after recording.
```

### Git
```
Initialize a git repo, commit all the code/outputs with a clear message, and
push it to my GitHub account so the grader can see real commit history (not an
empty repo like last time).
```

## Note on creativity / improvisation
Per the assignment's "use your creativity, don't need to do exactly like the
reference repo" instruction, I deliberately did **not** copy the reference
repo's React/FastAPI full-stack code. Instead I built three smaller, fully
working, from-scratch Python projects that each hit every CRISP-DM stage with
real metrics and real plots — something I could actually explain end-to-end in
the walkthrough video.
