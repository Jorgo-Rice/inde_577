"""Student linear regression: analytic cases, solvers, references, failure modes."""

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression as SklearnLinearRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms import LinearRegression, create_student_algorithm
from dsm_project.algorithms.student.linear_regression import ridge_objective


def _problem(rows: int = 80, columns: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(rows, columns)) * [1.0, 3.0, 0.5, 2.0][:columns]
    coef = np.array([1.5, -2.0, 0.7, 0.0])[:columns]
    targets = features @ coef + 4.0 + rng.normal(scale=0.3, size=rows)
    return features, targets


def test_recovers_an_exact_line_by_hand() -> None:
    features = np.array([[0.0], [1.0], [2.0], [3.0]])
    model = LinearRegression().fit(features, 2.0 * features[:, 0] + 1.0)

    np.testing.assert_allclose(model.coef_, [2.0], atol=1e-12)
    assert model.intercept_ == pytest.approx(1.0)
    assert model.objective_ == pytest.approx(0.0, abs=1e-20)
    np.testing.assert_allclose(model.predict([[10.0]]), [21.0])


def test_ridge_one_feature_matches_the_closed_form_by_hand() -> None:
    # Centered x = (-1, 0, 1), centered y = (-2, 0, 2): w = sum(xy) / (sum(x^2) + a)
    features = np.array([[1.0], [2.0], [3.0]])
    targets = np.array([2.0, 4.0, 6.0])
    model = LinearRegression(alpha=2.0).fit(features, targets)

    assert model.coef_[0] == pytest.approx(4.0 / (2.0 + 2.0))
    assert model.intercept_ == pytest.approx(4.0 - 2.0 * 1.0)


@pytest.mark.parametrize("alpha", [0.0, 0.5, 25.0])
def test_exact_solver_matches_scikit_learn(alpha) -> None:
    features, targets = _problem()
    student = LinearRegression(alpha=alpha).fit(features, targets)
    trusted = (SklearnLinearRegression() if alpha == 0 else Ridge(alpha=alpha)).fit(
        features, targets
    )

    np.testing.assert_allclose(student.coef_, trusted.coef_, rtol=1e-9, atol=1e-10)
    assert student.intercept_ == pytest.approx(trusted.intercept_, rel=1e-9)
    np.testing.assert_allclose(
        student.predict(features), trusted.predict(features), rtol=1e-9
    )


@pytest.mark.parametrize("alpha", [0.0, 10.0])
def test_gradient_descent_reaches_the_exact_solution(alpha) -> None:
    features, targets = _problem()
    features = StandardScaler().fit_transform(features)
    exact = LinearRegression(alpha=alpha).fit(features, targets)
    iterative = LinearRegression(
        alpha=alpha, solver="gradient_descent", learning_rate=0.5, tol=1e-10
    ).fit(features, targets)

    assert iterative.converged_
    np.testing.assert_allclose(iterative.coef_, exact.coef_, atol=1e-8)
    assert iterative.intercept_ == pytest.approx(exact.intercept_, abs=1e-8)
    assert np.all(np.diff(iterative.loss_history_) <= 1e-12)  # never increases


def test_exact_solution_minimizes_the_objective() -> None:
    features, targets = _problem()
    model = LinearRegression(alpha=3.0).fit(features, targets)
    rng = np.random.default_rng(1)
    for _ in range(20):
        nudge = rng.normal(scale=1e-3, size=model.coef_.shape)
        assert model.objective_ < ridge_objective(
            features, targets, model.coef_ + nudge, model.intercept_, 3.0
        )
        assert model.objective_ < ridge_objective(
            features, targets, model.coef_, model.intercept_ + 1e-3, 3.0
        )


def test_collinear_features_give_the_minimum_norm_solution() -> None:
    features, targets = _problem(columns=2)
    duplicated = np.column_stack([features, features[:, 0]])  # rank 2, three columns
    model = LinearRegression().fit(duplicated, targets)
    trusted, *_ = np.linalg.lstsq(
        duplicated - duplicated.mean(axis=0), targets - targets.mean(), rcond=None
    )

    assert model.rank_ == 2
    np.testing.assert_allclose(model.coef_, trusted, atol=1e-10)
    assert model.coef_[0] == pytest.approx(model.coef_[2])  # weight split evenly


def test_ridge_shrinks_coefficients_as_alpha_grows() -> None:
    features, targets = _problem()
    norms = [
        np.linalg.norm(LinearRegression(alpha=a).fit(features, targets).coef_)
        for a in (0.0, 1.0, 10.0, 100.0, 1e4)
    ]
    assert all(
        later < earlier for earlier, later in zip(norms[:-1], norms[1:], strict=True)
    )


def test_fitting_is_deterministic_and_output_shapes_hold() -> None:
    features, targets = _problem()
    for solver in ("exact", "gradient_descent"):
        first = LinearRegression(solver=solver).fit(
            StandardScaler().fit_transform(features), targets
        )
        second = LinearRegression(solver=solver).fit(
            StandardScaler().fit_transform(features), targets
        )
        np.testing.assert_array_equal(first.coef_, second.coef_)
        assert first.coef_.shape == (4,)
        assert first.predict(features[:7]).shape == (7,)
        assert first.n_features_in_ == 4


def test_composes_with_pipelines_cross_validation_and_registry() -> None:
    features, targets = _problem()
    pipeline = make_pipeline(
        StandardScaler(), create_student_algorithm("linear_regression", alpha=1.0)
    )
    scores = cross_val_score(pipeline, features, targets, cv=5, scoring="r2")
    assert scores.min() > 0.9


def test_gradient_descent_reports_divergence_and_non_convergence() -> None:
    features, targets = _problem()
    with pytest.raises(FloatingPointError, match="diverged"):
        LinearRegression(solver="gradient_descent", learning_rate=5.0).fit(
            features * 100, targets
        )
    with pytest.warns(ConvergenceWarning):
        model = LinearRegression(
            solver="gradient_descent", learning_rate=1e-4, max_iter=5
        ).fit(features, targets)
    assert not model.converged_
    assert model.n_iter_ == 5


@pytest.mark.parametrize(
    "parameters",
    [
        {"alpha": -1.0},
        {"alpha": float("inf")},
        {"solver": "normal_equations"},
        {"learning_rate": 0.0},
        {"max_iter": 0},
        {"tol": -1.0},
    ],
)
def test_invalid_parameters_are_rejected(parameters) -> None:
    with pytest.raises(ValueError):
        LinearRegression(**parameters)


def test_invalid_data_and_unfitted_use_are_rejected() -> None:
    features, targets = _problem()
    model = LinearRegression()
    with pytest.raises(RuntimeError, match="fit must be called"):
        model.predict(features)
    with pytest.raises(ValueError, match="two-dimensional"):
        model.fit(features[:, 0], targets)
    with pytest.raises(ValueError, match="one value per observation"):
        model.fit(features, targets[:-1])
    with pytest.raises(ValueError, match="finite"):
        model.fit(np.where(features > 2, np.nan, features), targets)
    with pytest.raises(ValueError, match="finite"):
        model.fit(features, np.full_like(targets, np.inf))
    model.fit(features, targets)
    with pytest.raises(ValueError, match="expected 4 features"):
        model.predict(features[:, :3])
