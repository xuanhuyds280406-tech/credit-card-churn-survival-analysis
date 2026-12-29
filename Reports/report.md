## Comparison of the Classification and Survival Models

### 1. Objective
This section checks whether two different approaches to churn prediction identify the same high-risk customers. The two outputs answer different questions:

- **Classification:** how likely is this customer to be a churner?
- **Survival analysis:** how likely is this customer to have churned by a given month?

Because the probabilities are not defined in the same way, the comparison focuses on **ranking and overlap**, not on whether the numbers are equal.

### 2. Method
- **Test set:** the same 2,026 customers, matched one-to-one by `CLIENTNUM` (325 churners, about 16%).
- **Classification model:** sigmoid-calibrated LightGBM.
- **Survival model:** discrete-time hazard model with LightGBM, using its uncalibrated probabilities.
- **Survival score:** probability of churning by month 36, the same horizon for every customer.
- **High-risk group:** the classifier flags 368 customers (threshold 0.24). The same number of top-ranked customers is taken from the survival model.

### 3. Results

#### 3.1 Predictive performance

| Metric | Classification | Survival |
|---|---|---|
| ROC AUC | 0.9925 | 0.9838 |
| Churners captured (recall) | 96.0% | 91.4% |
| Flagged customers who churned (precision) | 84.8% | 80.7% |

The Spearman rank correlation between the two scores is **0.91**, showing that the models order customers in a very similar way.

#### 3.2 Overlap of high-risk customers

| Group | Customers | Churners | Churn rate |
|---|---|---|---|
| Flagged by both | 336 | 294 | 87.5% |
| Classification only | 32 | 18 | 56.2% |
| Survival only | 32 | 3 | 9.4% |
| Flagged by neither | 1,626 | 10 | 0.6% |

The two models share 336 of their 368 flagged customers (**91.3%**).

#### 3.3 Largest disagreements
The ten customers with the largest rank differences did not churn, and both models gave them very low risk (below 2% by month 36). These rank gaps come from small differences among many near-zero scores and have no practical impact.

### 4. Discussion
- The two approaches **agree strongly** on who is at risk. Customers flagged by both are the most reliable group to prioritise for retention.
- Where they disagree, the classifier is more often correct. This is expected, since it was trained directly to separate churners from non-churners.
- The survival model adds what the classifier cannot: an estimate of **when** the risk builds up, for example over the next 3, 6, 9 or 12 months.

### 5. Limitations
- Both models learn from the same data, so their agreement does not independently prove that either is correct.
- The data is a single snapshot. Transaction variables may already reflect customers who are leaving, so real-world performance may be lower.
- The models predict who is likely to leave, not which action would retain them.