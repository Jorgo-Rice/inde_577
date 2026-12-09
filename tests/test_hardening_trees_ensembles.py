"""Hardening tests for the trees and ensembles, and RandomForestRegressor.

Covers hyperparameter validation (in ``__init__`` and again in ``fit`` after
``set_params``), use before ``fit``, label validation, zero sample weights,
and the student random forest regressor.
"""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_friedman1
from sklearn.ensemble import RandomForestRegressor as TrustedForestRegressor
from sklearn.exceptions import NotFittedError as SklearnNotFittedError
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from dsm_project.algorithms.student._checks import NotFittedError
from dsm_project.algorithms.student.ensembles import (
    GradientBoostingBinaryClassifier,
    RandomForest,
    RandomForestRegressor,
)
from dsm_project.algorithms.student.trees import (
    ClassificationTree,
    RegressionTree,
    best_regression_split,
    best_split,
    gini_impurity,
)

CLASSIFIERS = (ClassificationTree, RandomForest, GradientBoostingBinaryClassifier)
REGRESSORS = (RegressionTree, RandomForestRegressor)
SMALL = {RandomForest: {"n_estimators": 3}, RandomForestRegressor: {"n_estimators": 3}}
SMALL[GradientBoostingBinaryClassifier] = {"n_estimators": 3}


def _small(factory, **parameters):
    return factory(**{**SMALL.get(factory, {}), **parameters})


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(577)
    features = rng.normal(size=(80, 4))
    labels = (features[:, 0] + features[:, 1] > 0).astype(int)
    values = np.sin(features[:, 0]) + features[:, 1] ** 2 + rng.normal(0, 0.1, 80)
    return features, labels, values


def _fit(model, data):
    features, labels, values = data
    targets = values if isinstance(model, REGRESSORS) else labels
    return model.fit(features, targets)


# --------------------------------------------------------------------------
# Hyperparameter validation
# --------------------------------------------------------------------------

INVALID = [
    (ClassificationTree, {"criterion": "mse"}),
    (ClassificationTree, {"max_depth": -1}),
    (ClassificationTree, {"min_samples_split": 1}),
    (ClassificationTree, {"min_impurity_decrease": np.nan}),
    (ClassificationTree, {"class_weight": {0: 0.0}}),
    (ClassificationTree, {"class_weight": "auto"}),
    (ClassificationTree, {"max_features": 1.5}),
    (ClassificationTree, {"random_state": -1}),
    (RegressionTree, {"max_depth": 2.5}),
    (RegressionTree, {"min_samples_leaf": 0}),
    (RegressionTree, {"min_impurity_decrease": np.inf}),
    (RegressionTree, {"max_features": "log"}),
    (RandomForest, {"n_estimators": 0}),
    (RandomForest, {"bootstrap": "yes"}),
    (RandomForest, {"criterion": "mse"}),
    (RandomForest, {"max_features": 0}),
    (RandomForest, {"min_samples_leaf": 0}),
    (RandomForest, {"class_weight": "auto"}),
    (RandomForestRegressor, {"n_estimators": 0}),
    (RandomForestRegressor, {"bootstrap": 1}),
    (RandomForestRegressor, {"oob_score": True, "bootstrap": False}),
    (RandomForestRegressor, {"max_depth": -1}),
    (RandomForestRegressor, {"max_features": 2.5}),
    (GradientBoostingBinaryClassifier, {"n_estimators": 0}),
    (GradientBoostingBinaryClassifier, {"learning_rate": np.nan}),
    (GradientBoostingBinaryClassifier, {"subsample": 1.5}),
    (GradientBoostingBinaryClassifier, {"max_depth": -1}),
    (GradientBoostingBinaryClassifier, {"min_samples_leaf": 0}),
]


@pytest.mark.parametrize(("factory", "parameters"), INVALID)
def test_invalid_hyperparameters_fail_at_construction(factory, parameters) -> None:
    with pytest.raises(ValueError):
        factory(**parameters)


@pytest.mark.parametrize(("factory", "parameters"), INVALID)
def test_invalid_set_params_is_caught_by_fit(factory, parameters, data) -> None:
    model = _small(factory)
    model.set_params(**parameters)  # bypasses __init__, as grid search does
    with pytest.raises(ValueError):
        _fit(model, data)
    assert not hasattr(model, "estimators_") and not hasattr(model, "tree_")


def test_forest_with_zero_trees_no_longer_fits(data) -> None:
    forest = RandomForest(n_estimators=3).set_params(n_estimators=0)
    with pytest.raises(ValueError, match="n_estimators must be a positive integer"):
        _fit(forest, data)


@pytest.mark.parametrize(
    ("factory", "parameters"),
    [
        (ClassificationTree, {"max_depth": True}),
        (ClassificationTree, {"min_samples_leaf": np.True_}),
        (ClassificationTree, {"max_features": True}),
        (ClassificationTree, {"max_features": np.nan}),
        (ClassificationTree, {"class_weight": {0: np.nan}}),
        (ClassificationTree, {"class_weight": {0: True}}),
        (ClassificationTree, {"random_state": True}),
        (RegressionTree, {"min_impurity_decrease": np.nan}),
        (RegressionTree, {"min_impurity_decrease": False}),
        (RegressionTree, {"max_depth": 3.0}),
        (RegressionTree, {"min_samples_split": 2.0}),
        (RandomForest, {"n_estimators": True}),
        (RandomForest, {"n_estimators": 10.0}),
        (RandomForest, {"bootstrap": 1}),
        (RandomForestRegressor, {"oob_score": 0}),
        (RandomForestRegressor, {"min_samples_leaf": 1.5}),
        (GradientBoostingBinaryClassifier, {"learning_rate": True}),
        (GradientBoostingBinaryClassifier, {"learning_rate": np.inf}),
        (GradientBoostingBinaryClassifier, {"subsample": np.nan}),
        (GradientBoostingBinaryClassifier, {"n_estimators": 5.0}),
    ],
)
def test_nan_bool_and_fractional_hyperparameters_are_rejected(
    factory, parameters
) -> None:
    with pytest.raises(ValueError):
        factory(**parameters)


@pytest.mark.parametrize(
    ("factory", "parameters"),
    [
        (
            ClassificationTree,
            {"max_depth": 3, "min_samples_split": 4, "min_samples_leaf": 2,
             "max_features": 2, "random_state": 5},
        ),
        (
            RegressionTree,
            {"max_depth": 3, "min_samples_leaf": 2, "max_features": 3,
             "random_state": 1},
        ),
        (
            RandomForest,
            {"n_estimators": 4, "max_depth": 3, "max_features": 2, "random_state": 0},
        ),
        (
            RandomForestRegressor,
            {"n_estimators": 4, "min_samples_split": 5, "max_features": 2,
             "random_state": 0},
        ),
        (
            GradientBoostingBinaryClassifier,
            {"n_estimators": 4, "max_depth": 2, "min_samples_leaf": 3,
             "random_state": 0},
        ),
    ],
)  # fmt: skip
def test_numpy_integers_are_accepted_and_match_python_ints(
    factory, parameters, data
) -> None:
    numpy_parameters = {key: np.int64(value) for key, value in parameters.items()}
    features = data[0]
    plain = _fit(factory(**parameters), data)
    numpy = _fit(factory(**numpy_parameters), data)
    method = "predict_proba" if hasattr(plain, "predict_proba") else "predict"
    np.testing.assert_array_equal(
        getattr(plain, method)(features), getattr(numpy, method)(features)
    )


def test_numpy_bools_and_floats_are_accepted(data) -> None:
    forest = RandomForestRegressor(
        n_estimators=2, bootstrap=np.True_, max_features=np.float64(0.5)
    )
    assert _fit(forest, data).predict(data[0]).shape == (80,)


# --------------------------------------------------------------------------
# Use before fit
# --------------------------------------------------------------------------


@pytest.mark.parametrize("factory", CLASSIFIERS + REGRESSORS)
def test_prediction_before_fit_raises_not_fitted_error(factory) -> None:
    model = factory()
    with pytest.raises(NotFittedError, match="fit must be called") as caught:
        model.predict([[0.0, 1.0]])
    assert isinstance(caught.value, RuntimeError)
    assert isinstance(caught.value, SklearnNotFittedError)


def test_every_unfitted_method_raises_not_fitted_error() -> None:
    tree = RegressionTree()
    calls = [
        lambda: tree.apply([[0.0]]),
        tree.get_depth,
        tree.get_n_leaves,
        tree.export_text,
        lambda: ClassificationTree().predict_proba([[0.0]]),
        lambda: RandomForest().predict_proba([[0.0]]),
    ]
    boosting = GradientBoostingBinaryClassifier(max_depth=1)
    calls += [
        lambda: boosting.decision_function([[0.0]]),
        lambda: boosting.predict_proba([[0.0]]),
        lambda: next(boosting.staged_predict_proba([[0.0]])),
        lambda: boosting.stump_contribution(0, [0.0]),
    ]
    for call in calls:
        with pytest.raises(NotFittedError, match="fit must be called"):
            call()


# --------------------------------------------------------------------------
# Label and data validation
# --------------------------------------------------------------------------


@pytest.mark.parametrize("factory", CLASSIFIERS)
@pytest.mark.parametrize(
    ("labels", "message"),
    [
        (np.array([0.0, 1.0, np.nan, 1.0]), "missing"),
        (np.array(["a", "b", None, "a"], dtype=object), "missing"),
        (np.array([1, 1, 1, 1]), "at least two classes"),
    ],
)
def test_classifiers_reject_missing_and_single_class_labels(
    factory, labels, message
) -> None:
    features = np.arange(8, dtype=float).reshape(4, 2)
    with pytest.raises(ValueError, match=message):
        _small(factory).fit(features, labels)


def test_forest_still_handles_single_class_bootstrap_samples() -> None:
    # With two rows, many bootstrap samples contain one class only; the
    # forest's trees must accept them even though a lone tree's fit does not.
    forest = RandomForest(n_estimators=25, random_state=0).fit(
        [[0.0, 1.0], [1.0, 0.0]], [0, 1]
    )
    probabilities = forest.predict_proba([[0.0, 1.0], [1.0, 0.0]])
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_feature_count_and_stump_arguments_are_checked(data) -> None:
    features, labels, values = data
    forest = RandomForestRegressor(n_estimators=2, random_state=0).fit(features, values)
    with pytest.raises(ValueError, match="wrong shape"):
        forest.predict(features[:, :2])
    with pytest.raises(ValueError, match="finite"):
        forest.predict(np.full((1, 4), np.nan))
    stumps = GradientBoostingBinaryClassifier(n_estimators=3, max_depth=1).fit(
        features, labels
    )
    with pytest.raises(ValueError, match="out of range"):
        stumps.stump_contribution(-1, [0.0])
    with pytest.raises(ValueError, match="out of range"):
        stumps.stump_contribution(True, [0.0])
    with pytest.raises(ValueError, match="finite"):
        stumps.stump_contribution(0, [np.nan])


def test_impurity_helpers_reject_invalid_counts() -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        gini_impurity([1.0, -1.0, 2.0])
    with pytest.raises(ValueError, match="nonnegative"):
        gini_impurity([np.nan, 1.0])
    with pytest.raises(ValueError, match="criterion"):
        best_split(np.zeros((2, 1)), np.eye(2), criterion="mse")


# --------------------------------------------------------------------------
# Zero sample weights
# --------------------------------------------------------------------------


@pytest.fixture
def zero_weight_case():
    rng = np.random.default_rng(0)
    features = rng.random((30, 2))
    weights = np.ones(30)
    weights[:15] = 0.0
    return features, weights


def test_regression_tree_with_zero_weights_no_longer_divides_by_zero(
    zero_weight_case,
) -> None:
    features, weights = zero_weight_case
    targets = features[:, 1]
    tree = RegressionTree().fit(features, targets, sample_weight=weights)

    assert np.isfinite(tree.predict(features)).all()
    assert (tree.tree_["weighted_n_samples"] > 0).all()
    # Weight zero is the same as leaving the row out.
    omitted = RegressionTree().fit(features[15:], targets[15:])
    np.testing.assert_array_equal(tree.predict(features), omitted.predict(features))


def test_classification_tree_with_zero_weights_gives_finite_probabilities(
    zero_weight_case,
) -> None:
    features, weights = zero_weight_case
    labels = (features[:, 1] > 0.5).astype(int)
    tree = ClassificationTree(criterion="entropy").fit(
        features, labels, sample_weight=weights
    )

    probabilities = tree.predict_proba(features)
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert (tree.tree_["weighted_n_samples"] > 0).all()
    omitted = ClassificationTree(criterion="entropy").fit(features[15:], labels[15:])
    np.testing.assert_array_equal(probabilities, omitted.predict_proba(features))


def test_scattered_zero_weights_keep_classes_and_finite_leaves() -> None:
    rng = np.random.default_rng(3)
    features = rng.normal(size=(60, 3))
    labels = rng.integers(0, 3, 60)
    weights = rng.integers(0, 2, 60).astype(float)
    weights[labels == 2] = 0.0  # a class present only in zero-weight rows
    tree = ClassificationTree().fit(features, labels, sample_weight=weights)

    assert tree.classes_.tolist() == [0, 1, 2]
    probabilities = tree.predict_proba(features)
    assert np.isfinite(probabilities).all()
    assert (probabilities[:, 2] == 0).all()


def test_split_helpers_never_leave_a_zero_weight_child(zero_weight_case) -> None:
    features, weights = zero_weight_case
    targets = features[:, 1]
    feature, threshold, impurity = best_regression_split(features, targets, weights)
    goes_left = features[:, feature] <= threshold
    assert weights[goes_left].sum() > 0 and weights[~goes_left].sum() > 0
    assert np.isfinite(impurity)

    one_hot = np.eye(2)[(targets > 0.5).astype(int)] * weights[:, None]
    feature, threshold, impurity = best_split(features, one_hot)
    goes_left = features[:, feature] <= threshold
    assert weights[goes_left].sum() > 0 and weights[~goes_left].sum() > 0


def test_invalid_sample_weights_are_rejected(zero_weight_case) -> None:
    features, _ = zero_weight_case
    targets = features[:, 0]
    for weights in (np.zeros(30), np.full(30, np.nan), -np.ones(30), np.ones(29)):
        with pytest.raises(ValueError, match="sample_weight"):
            RegressionTree().fit(features, targets, sample_weight=weights)


# --------------------------------------------------------------------------
# RandomForestRegressor
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def friedman():
    features, targets = make_friedman1(n_samples=500, noise=1.0, random_state=0)
    return train_test_split(features, targets, test_size=0.4, random_state=0)


@pytest.fixture(scope="module")
def friedman_forest(friedman):
    train_x, _, train_y, _ = friedman
    return RandomForestRegressor(n_estimators=60, oob_score=True, random_state=0).fit(
        train_x, train_y
    )


def test_one_unrandomized_tree_equals_a_single_regression_tree(friedman) -> None:
    train_x, test_x, train_y, _ = friedman
    forest = RandomForestRegressor(
        n_estimators=1, bootstrap=False, max_features=None, random_state=0
    ).fit(train_x, train_y)
    tree = RegressionTree().fit(train_x, train_y)

    np.testing.assert_array_equal(forest.predict(test_x), tree.predict(test_x))


def test_regressor_is_reproducible_and_seed_dependent(friedman) -> None:
    train_x, test_x, train_y, _ = friedman

    def grow(seed):
        return RandomForestRegressor(
            n_estimators=5, max_features=0.5, random_state=seed
        ).fit(train_x, train_y)

    np.testing.assert_array_equal(grow(1).predict(test_x), grow(1).predict(test_x))
    assert not np.array_equal(grow(1).predict(test_x), grow(2).predict(test_x))


def test_regressor_prediction_is_the_mean_of_its_trees(friedman_forest, friedman):
    test_x = friedman[1]
    manual = np.mean([tree.predict(test_x) for tree in friedman_forest.estimators_], 0)

    np.testing.assert_allclose(friedman_forest.predict(test_x), manual, rtol=1e-12)
    assert len(friedman_forest.estimators_) == 60
    assert friedman_forest.n_features_in_ == 10
    assert len({tree.random_state for tree in friedman_forest.estimators_}) == 60
    np.testing.assert_allclose(friedman_forest.feature_importances_.sum(), 1.0)


def test_forest_beats_a_single_deep_tree(friedman_forest, friedman) -> None:
    train_x, test_x, train_y, test_y = friedman
    tree = RegressionTree().fit(train_x, train_y)

    def rmse(model):
        return mean_squared_error(test_y, model.predict(test_x)) ** 0.5

    assert rmse(friedman_forest) < 0.75 * rmse(tree)


def test_out_of_bag_score_tracks_held_out_r2(friedman_forest, friedman) -> None:
    train_x, test_x, train_y, test_y = friedman
    held_out = r2_score(test_y, friedman_forest.predict(test_x))

    assert friedman_forest.oob_prediction_.shape == (len(train_y),)
    assert np.isfinite(friedman_forest.oob_prediction_).all()  # 60 trees
    assert abs(friedman_forest.oob_score_ - held_out) < 0.1
    # Out-of-bag predictions are honest; in-bag ones are optimistic.
    assert friedman_forest.score(train_x, train_y) > friedman_forest.oob_score_


def test_oob_attributes_only_when_requested(friedman) -> None:
    train_x, _, train_y, _ = friedman
    forest = RandomForestRegressor(n_estimators=2, random_state=0).fit(train_x, train_y)
    assert not hasattr(forest, "oob_score_")
    assert not hasattr(forest, "oob_prediction_")


def test_regressor_is_comparable_to_trusted_forest(friedman_forest, friedman) -> None:
    # Different random number generators make exact agreement impossible.
    train_x, test_x, train_y, test_y = friedman
    trusted = TrustedForestRegressor(n_estimators=60, random_state=0).fit(
        train_x, train_y
    )
    student_r2 = r2_score(test_y, friedman_forest.predict(test_x))
    trusted_r2 = r2_score(test_y, trusted.predict(test_x))

    assert abs(student_r2 - trusted_r2) < 0.05
    assert student_r2 > 0.7


def test_regressor_works_with_sklearn_cloning(friedman) -> None:
    train_x, test_x, train_y, _ = friedman
    forest = RandomForestRegressor(n_estimators=3, max_depth=4, random_state=7)
    copy = clone(forest).fit(train_x, train_y)

    assert copy.get_params() == forest.get_params()
    np.testing.assert_array_equal(
        copy.predict(test_x), forest.fit(train_x, train_y).predict(test_x)
    )
