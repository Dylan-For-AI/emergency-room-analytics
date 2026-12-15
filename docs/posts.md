# ER Pressure — social posts

## LinkedIn (long post)

**Hook:**
> 9,216 emergency room visits. One question: where does the waiting hurt most?

**Body:**

I built an analytics + AI portfolio project around a synthetic ER dataset. The goal wasn't to predict a disease. It was to answer 5 operational questions a hospital director actually cares about.

What I found:
1. Congestion concentrates in specific department × time-slot cells — relative to each department's own baseline.
2. Satisfaction is 73% missing and statistically independent of wait time. Every satisfaction KPI must show coverage.
3. Admission is a synthetic ~50/50 split, so structural overload can't be separated from flow bottleneck yet.
4. Peaks are predictable by day/hour — staff around total backlog, not headcount.
5. Age-group waits are close — but this needs auditing on the same admission pathway.

Then the AI layer. I trained a transparent logistic regression (pure NumPy, IRLS) with 5-fold CV, calibration, permutation importance and a fairness slice audit.

**5-fold CV ROC-AUC = 0.5065.** That's chance.

So instead of overfitting to fake a story, I shipped the negative result and specified what data would make the model useful: queue length at arrival, triage acuity, staffing, real timestamps.

Stack: Python, pandas, NumPy, matplotlib, Flask, Chart.js, pytest, GitHub Actions.
Dashboard: [link]
Repo: [link]

Feedback very welcome.

**Hashtags:** #data #ai #healthcare #analytics #portfolio

---

## X / Twitter (thread, 5 tweets)

**Tweet 1:**
> 9,216 ER visits. 5 questions. 1 AI that failed.
> I shipped the failure anyway — here's why 🧵
*(attach: dashboard header + KPIs screenshot)*

**Tweet 2:**
> Question 1: where is congestion?
> Heatmap department × time slot, relative to each department's own baseline.
> Absolute peak = [dept / slot — X min]
*(attach: Q1 screenshot)*

**Tweet 3:**
> Question 2: does wait time hurt satisfaction?
> Data audit: 73% missing, Spearman ρ ≈ -0.02.
> No causal signal. Reported honestly.
*(attach: Q2 screenshot)*

**Tweet 4:**
> Then I trained a logistic regression — 5-fold CV ROC-AUC = 0.5065.
> That's chance.
> So I published the negative result. AUC CI 95% crosses 0.50.
*(attach: AI panel screenshot)*

**Tweet 5:**
> Stack: Python, pandas, NumPy (IRLS), Flask, Chart.js, pytest, GitHub Actions.
> Live: [link]
> Repo: [link]
> Fairness audit included. Protected attributes excluded from features.

---

## Instagram Reels / Stories
Reuse `docs/video_script.md` video. Caption: "Built an ER analytics dashboard. The AI said no. I shipped it anyway."

## Threads
> Built an ER analytics dashboard + AI feasibility audit.
> 9,216 synthetic visits. 5 questions. 1 model with AUC 0.5065 (chance).
> Published the negative result + fairness audit.
> Dashboard: [link]
> Repo: [link]
> Not a clinical tool. Portfolio project. Feedback welcome.
