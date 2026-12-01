"""Models. Every model has the same interface so train.py / evaluate.py never care which it is:

    m.fit(df, features)        # df has `label` (0..5) + feature columns (+ posteam, down, ...)
    m.predict_proba(df) -> np.ndarray of shape (n, 6), rows sum to 1, column order = LABELS

Owner: Part 3 (Models).
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import N_CLASSES, SEED


def _full_proba(clf, X, n=N_CLASSES):
    """predict_proba padded to all classes (in case a class was absent in training)."""
    p = np.zeros((len(X), n))
    p[:, clf.classes_.astype(int)] = clf.predict_proba(X)
    return p


class Majority:
    """Always predicts the training class frequencies."""
    def fit(self, df, features):
        self.p = np.bincount(df["label"], minlength=N_CLASSES) / len(df)
        return self

    def predict_proba(self, df):
        return np.tile(self.p, (len(df), 1))


class TeamTendency:
    """Proposal's 2nd baseline: the offense's class distribution in this down & distance bucket,
    from training data. Falls back to league-wide bucket, then overall (additive smoothing)."""
    def __init__(self, alpha=1.0, min_count=20):
        self.alpha, self.min_count = alpha, min_count

    @staticmethod
    def _bucket(df):
        dist = np.select([df.ydstogo <= 2, df.ydstogo <= 6, df.ydstogo <= 10], [0, 1, 2], 3)
        return df["down"].astype(int).astype(str) + "_" + dist.astype(str)

    def fit(self, df, features):
        b = self._bucket(df)
        y = df["label"].to_numpy()
        self.overall = np.bincount(y, minlength=N_CLASSES) + self.alpha
        self.overall /= self.overall.sum()
        self.league, self.team = {}, {}
        for k, idx in df.groupby(b).indices.items():
            self.league[k] = np.bincount(y[idx], minlength=N_CLASSES)
        for k, idx in df.groupby([df["posteam"], b]).indices.items():
            self.team[k] = np.bincount(y[idx], minlength=N_CLASSES)
        return self

    def predict_proba(self, df):
        out = np.empty((len(df), N_CLASSES))
        for i, (t, b) in enumerate(zip(df["posteam"], self._bucket(df))):
            prior = self.league.get(b, np.zeros(N_CLASSES)) + self.alpha * self.overall * N_CLASSES
            prior = prior / prior.sum()
            c = self.team.get((t, b))
            if c is None or c.sum() < self.min_count:
                out[i] = prior
            else:
                p = c + self.alpha * N_CLASSES * prior
                out[i] = p / p.sum()
        return out


class LogReg:
    """Baseline: multinomial logistic regression (impute + missing indicators + scale)."""
    def __init__(self, C=1.0, class_weight=None):
        self.C, self.class_weight = C, class_weight

    def fit(self, df, features):
        self.features = features
        self.clf = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
            LogisticRegression(C=self.C, max_iter=2000, class_weight=self.class_weight))
        self.clf.fit(df[features], df["label"])
        return self

    def predict_proba(self, df):
        return _full_proba(self.clf, df[self.features])


def _gbm(**kw):
    params = dict(learning_rate=0.05, max_iter=500, max_leaf_nodes=31, l2_regularization=1.0,
                  early_stopping=True, validation_fraction=0.1, n_iter_no_change=30,
                  random_state=SEED)
    params.update(kw)
    return HistGradientBoostingClassifier(**params)


class GBM6:
    """Single 6-class gradient-boosted model (handles NaN natively)."""
    def __init__(self, **kw):
        self.kw = kw

    def fit(self, df, features):
        self.features = features
        self.clf = _gbm(**self.kw).fit(df[features], df["label"])
        return self

    def predict_proba(self, df):
        return _full_proba(self.clf, df[self.features])


class TwoStageGBM:
    """Proposed approach: P(run/pass) x P(direction | run/pass), each its own GBM.
    P(class = 3*pass + d) = P(pass) * P(d | pass)."""
    def __init__(self, **kw):
        self.kw = kw

    def fit(self, df, features):
        self.features = features
        is_pass = (df["label"] >= 3).astype(int)
        direction = df["label"] % 3
        self.rp = _gbm(**self.kw).fit(df[features], is_pass)
        run, pas = is_pass == 0, is_pass == 1
        self.dir_run = _gbm(**self.kw).fit(df.loc[run, features], direction[run])
        self.dir_pass = _gbm(**self.kw).fit(df.loc[pas, features], direction[pas])
        return self

    def predict_proba(self, df):
        X = df[self.features]
        p_pass = _full_proba(self.rp, X, 2)[:, 1:2]
        d_run = _full_proba(self.dir_run, X, 3)
        d_pass = _full_proba(self.dir_pass, X, 3)
        return np.hstack([(1 - p_pass) * d_run, p_pass * d_pass])


MODELS = {
    "majority": Majority,
    "team_tendency": TeamTendency,
    "logreg": LogReg,
    "gbm6": GBM6,
    "two_stage": TwoStageGBM,
}
