"""
Survival model classes shared by the training notebook and the app.

Every model has the same interface: fit(X, y), predict_survival_function(X) and predict(X).
y is the structured array made by sksurv's Surv.from_arrays (event first, then time).
The month grid is stored on each fitted object, so a model loaded with joblib needs nothing
from the notebook. Heavy libraries are imported only by the class that uses them.
"""
import numpy as np


def unpack(y):
    """Return (duration as int, event as bool) from a structured survival array."""
    event, time = y.dtype.names[:2]
    return y[time].astype(int), y[event].astype(bool)


def set_time_grid(grid):
    """Set the months (entry month ... last training month) used by models fitted afterwards."""
    BaseSurv.default_grid = np.asarray(grid, dtype=int)


class BaseSurv:
    default_grid = None

    def _start_fit(self):
        if BaseSurv.default_grid is None:
            raise RuntimeError('Call set_time_grid(grid) before fitting')
        self.unique_times_ = BaseSurv.default_grid.copy()     # saved together with the model

    def predict(self, X):
        # risk score: total cumulative hazard, higher = riskier
        S = self.predict_survival_function(X)
        return -np.log(np.clip(S, 1e-8, 1)).sum(axis=1)


class CoxLL(BaseSurv):
    """lifelines Cox PH with the common interface. X must be a DataFrame."""

    def __init__(self, penalizer=0.001):
        self.penalizer = penalizer

    def fit(self, X, y):
        from lifelines import CoxPHFitter

        self._start_fit()
        dur, evt = unpack(y)
        self.model = CoxPHFitter(penalizer=self.penalizer).fit(X.assign(T=dur, E=evt), 'T', 'E')
        return self

    def predict_survival_function(self, X, return_array=True):
        times = self.unique_times_.astype(float)
        return self.model.predict_survival_function(X, times=times).T.values


class DiscreteBase(BaseSurv):
    """Discrete-time hazard models: one row per customer per month at risk."""

    def person_period(self, X, dur, evt):
        entry = self.unique_times_[0]
        idx = np.repeat(np.arange(len(dur)), np.maximum(dur - entry, 0))
        month = np.concatenate([np.arange(entry + 1, d + 1) for d in dur])
        label = ((month == dur[idx]) & evt[idx]).astype(int)
        return np.asarray(X, float)[idx], month, label

    def predict_survival_function(self, X, return_array=True):
        X = np.asarray(X, float)
        months = self.unique_times_[1:]
        h = self.hazard(np.repeat(X, len(months), axis=0), np.tile(months, len(X)))
        h = np.clip(h.reshape(len(X), len(months)), 1e-8, 1 - 1e-8)
        return np.hstack([np.ones((len(X), 1)), np.cumprod(1 - h, axis=1)])


class DiscreteLGBM(DiscreteBase):
    def __init__(self, num_leaves=15, min_child_samples=100, n_estimators=400, random_state=42):
        self.params = dict(num_leaves=num_leaves, min_child_samples=min_child_samples,
                           n_estimators=n_estimators, learning_rate=0.03, reg_lambda=1.0,
                           random_state=random_state, n_jobs=-1, verbose=-1)

    def fit(self, X, y):
        from lightgbm import LGBMClassifier

        self._start_fit()
        Xp, month, label = self.person_period(X, *unpack(y))
        self.model = LGBMClassifier(**self.params).fit(np.column_stack([Xp, month]), label)
        return self

    def hazard(self, X, month):
        return self.model.predict_proba(np.column_stack([X, month]))[:, 1]


class XGBAFT(BaseSurv):
    def __init__(self, dist='normal', scale=0.5, max_depth=3, rounds=400, random_state=42):
        self.dist, self.scale, self.rounds = dist, scale, rounds
        self.params = dict(objective='survival:aft', aft_loss_distribution=dist,
                           aft_loss_distribution_scale=scale, max_depth=max_depth,
                           learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                           seed=random_state)

    def fit(self, X, y):
        import xgboost as xgb

        self._start_fit()
        dur, evt = unpack(y)
        t = (dur - self.unique_times_[0]).astype(float)       # time since entry
        d = xgb.DMatrix(np.asarray(X, float))
        d.set_float_info('label_lower_bound', t)
        d.set_float_info('label_upper_bound', np.where(evt, t, np.inf))
        self.model = xgb.train(self.params, d, num_boost_round=self.rounds)
        return self

    def predict_survival_function(self, X, return_array=True):
        import xgboost as xgb
        from scipy.stats import norm

        mu = self.model.predict(xgb.DMatrix(np.asarray(X, float)), output_margin=True)
        since_entry = self.unique_times_[1:] - self.unique_times_[0]
        z = (np.log(since_entry)[None, :] - mu[:, None]) / self.scale
        if self.dist == 'normal':
            S = norm.sf(z)
        elif self.dist == 'logistic':
            S = 1 / (1 + np.exp(np.clip(z, -50, 50)))
        else:                                                 # extreme
            S = np.exp(-np.exp(np.clip(z, -50, 50)))
        return np.hstack([np.ones((len(mu), 1)), S])


class DiscreteNN(DiscreteBase):
    def __init__(self, random_state=42):
        self.random_state = random_state

    def inputs(self, X, month):
        import torch

        onehot = np.eye(len(self.unique_times_))[month - self.unique_times_[0]]
        return torch.tensor(np.hstack([(X - self.mean) / self.std, onehot]), dtype=torch.float32)

    def fit(self, X, y):
        import torch
        import torch.nn as nn

        self._start_fit()
        torch.manual_seed(self.random_state)
        X = np.asarray(X, float)
        self.mean, self.std = X.mean(0), X.std(0) + 1e-8
        Xp, month, label = self.person_period(X, *unpack(y))
        A, b = self.inputs(Xp, month), torch.tensor(label, dtype=torch.float32)
        self.net = nn.Sequential(nn.Linear(A.shape[1], 64), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        opt = torch.optim.AdamW(self.net.parameters(), lr=3e-3, weight_decay=1e-4)
        loss_fn = nn.BCEWithLogitsLoss()
        for epoch in range(30):
            for i in torch.randperm(len(b)).split(1024):
                opt.zero_grad()
                loss_fn(self.net(A[i]).squeeze(1), b[i]).backward()
                opt.step()
        return self

    def hazard(self, X, month):
        import torch

        self.net.eval()
        with torch.no_grad():
            return torch.sigmoid(self.net(self.inputs(X, month)).squeeze(1)).numpy()