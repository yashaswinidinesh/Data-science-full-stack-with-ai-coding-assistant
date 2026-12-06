# Video Walkthrough Script

Narration script for the YouTube walkthrough. Navigate each Colab notebook
while reading the matching section.

---

## Intro

> Hi, I'm Yashaswini. For this assignment I built three data science projects
> with Claude as my coding assistant, each following the CRISP-DM framework.
> Instead of copying the reference repo's big full-stack apps, I improvised
> with three smaller, fully-working Python projects, each also available as a
> tunable Colab notebook. Let me walk through all three.

---

## Colab 1 — Customer Segmentation

**(Markdown intro cell)**
> This project asks: can we split wholesale customers into actionable
> segments just from their annual spend across product categories — Fresh,
> Grocery, Milk, Frozen, Detergents, and Delicatessen?

**(Tunable parameters cell)**
> Here's the tunable parameters cell — I can change the number of clusters,
> or toggle the log transform, since spend data is naturally right-skewed.

**(Dataset cell / `df.head()`)**
> I simulate customers from 3 realistic business types: small retail,
> restaurants and hotels, and large grocery chains.

**(Elbow/silhouette plot)**
> This elbow and silhouette plot justifies choosing 3 clusters.

**(PCA scatter plot)**
> This PCA projection shows clean separation between the three segments.

**(Heatmap)**
> This heatmap shows average spend per cluster — the large-chain cluster
> clearly spends more across every category.

**(Crosstab)**
> And this cross-tab shows the clusters align almost perfectly with the true
> underlying business types.

---

## Colab 2 — Anomaly Detection

**(Markdown intro cell)**
> This project detects fraudulent transactions — using amount, hour,
> merchant risk score, and transaction velocity — with a realistic 2% fraud
> rate.

**(Tunable parameters cell)**
> Here I can tune the fraud rate or the number of Isolation Forest trees.

**(Dataset cell)**
> I compare three unsupervised models: Isolation Forest, One-Class SVM, and
> Local Outlier Factor.

**(Results dict output)**
> Here are the precision, recall, and F1 scores — Isolation Forest clearly
> wins, while Local Outlier Factor struggles since it's density-based and
> less suited to this feature mix.

**(PCA comparison plot)**
> This shows what each model actually flagged as anomalous, in PCA space.

**(Score distribution histogram)**
> And this histogram shows how cleanly Isolation Forest's anomaly scores
> separate fraud from normal transactions.

---

## Colab 3 — Time Series Forecasting

**(Markdown intro cell)**
> This project forecasts daily retail demand 60 days out, using two years of
> simulated data with trend, weekly and yearly seasonality, and a few promo
> spikes.

**(Tunable parameters cell)**
> Here I can change the forecast horizon or which lag features the ML model
> uses.

**(Series plot)**
> This is the raw demand series.

**(Results dict output)**
> I compare a naive seasonal baseline, Holt-Winters exponential smoothing,
> and Gradient Boosting with lag features — interestingly, the naive
> seasonal baseline was the most accurate, around 8.5% MAPE, a good reminder
> that simple baselines can beat ML.

**(Forecast comparison plot)**
> This chart shows all three forecasts against actuals.

**(Feature importance plot)**
> And this shows the 7-day lag mattered most to the Gradient Boosting model.

---

## Outro

> All three notebooks, the code, and the prompts I used with Claude are
> linked in my GitHub repo in the description. Thanks for watching.
