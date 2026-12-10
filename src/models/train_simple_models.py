import argparse
from functools import partial
import numpy as np
from joblib import dump
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

if __package__:
    from .train_climatology import FEATURES, HISTORY_FEATURES, Y, run
else:
    from train_climatology import FEATURES, HISTORY_FEATURES, Y, run


def fit_classifier(data, folds, fit, delays, args, dest, features, *, name):
    if fit[Y].nunique() == 1:
        classifier = DummyClassifier(strategy="prior")
    elif name == "logistic_regression":
        classifier = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=args.seed),
        )
    else:
        classifier = make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=12 if args.smoke else 200, min_samples_leaf=20,
                                   n_jobs=2, class_weight="balanced_subsample", random_state=args.seed),
        )
    classifier.fit(fit[features], fit[Y])
    dump(classifier, dest / f"{name}.joblib")

    def predict(rows):
        if len(classifier.classes_) == 1:
            return np.full(len(rows), float(classifier.classes_[0]))
        return classifier.predict_proba(rows[features])[:, 1]

    return predict, {"estimator": type(classifier).__name__}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model", choices=("logistic_regression", "random_forest"),
                        default="logistic_regression")
    args, remaining = parser.parse_known_args()
    run(args.model, FEATURES, partial(fit_classifier, name=args.model),
        history_features=HISTORY_FEATURES, argv=remaining, tasks=("onset", "watch", "trigger"))
