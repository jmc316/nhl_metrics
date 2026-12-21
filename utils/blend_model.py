import numpy as np

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class RFLogisticBlend(ClassifierMixin, BaseEstimator):
    '''
    Probability blend of a random forest and a regularized logistic regression:
    p = rf_weight * p_rf + (1 - rf_weight) * p_lr.

    The logistic regression is fit on all features except `lr_exclude_features` (label-encoded categoricals such as
    venue are not meaningful on a linear scale). Features are median-imputed and standardized for it. The fitted
    random forest is exposed as `rf_` so tree-based tools (e.g. SHAP TreeExplainer) can explain it.
    '''

    def __init__(self, rf=None, rf_weight=0.5, lr_alpha=333.0, lr_exclude_features=()):
        self.rf = rf
        self.rf_weight = rf_weight
        self.lr_alpha = lr_alpha
        self.lr_exclude_features = lr_exclude_features

    def fit(self, X, y):
        rf = self.rf if self.rf is not None else RandomForestClassifier()
        self.rf_ = clone(rf).fit(X, y)
        self.classes_ = self.rf_.classes_

        self.lr_features_ = [c for c in X.columns if c not in set(self.lr_exclude_features)]
        self.lr_ = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                                 LogisticRegression(alpha=self.lr_alpha, max_iter=1000))
        self.lr_.fit(X[self.lr_features_], y)
        return self

    @property
    def feature_names_in_(self):
        return self.rf_.feature_names_in_

    @property
    def n_features_in_(self):
        return self.rf_.n_features_in_

    def predict_proba(self, X):
        rf_probs = self.rf_.predict_proba(X)
        lr_probs = self.lr_.predict_proba(X[self.lr_features_])
        return self.rf_weight * rf_probs + (1 - self.rf_weight) * lr_probs

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def tree_component(model):
    '''Return the tree-based estimator inside `model` for SHAP (the model itself if it is not a blend).'''
    return getattr(model, 'rf_', model)
