"""Model Evidence: why this model, and how it did on users it never saw."""

import streamlit as st

from dsm_project.console import figures, ui
from dsm_project.console.evidence import holdout_performance

ui.header(
    "Model Evidence",
    "Why a simple model was promoted, and how it did on users it had never seen.",
)

loaded = ui.data()
threshold = loaded.scorer.decision_threshold
comparison = ui.evidence()

st.subheader("Seven model families, one protocol")
if comparison is not None:
    families = comparison.families
    softmax = families.loc["Softmax regression"]
    st.markdown(
        "Every notebook's selected model was scored on the **same development "
        f"folds** ({comparison.protocol['folds']}) by average precision, and "
        "compared with softmax regression fold by fold. The test users were not "
        "used."
    )
    chart, notes = st.columns([1.7, 1.3])
    with chart:
        st.plotly_chart(
            figures.family_comparison_figure(
                comparison.fold_ap, comparison.baseline_ap
            ),
            width="stretch",
        )
    with notes:
        best = families["mean_ap"].idxmax()
        ui.pm_note(
            "PM interpretation",
            [
                f"**A tie at the top.** Softmax regression ({softmax['mean_ap']:.3f}), "
                f"{best.lower() if best != 'Softmax regression' else 'it'} "
                f"({families.loc[best, 'mean_ap']:.3f}) and the neural network "
                f"({families.loc['Neural network', 'mean_ap']:.3f}) differ by less "
                "than their fold-to-fold noise. The tie went to the simplest, "
                "fastest, most explainable model.",
                f"**Flexibility did not help.** A single tree "
                f"({families.loc['Decision tree', 'mean_ap']:.3f}) loses on every "
                "fold, and 13 engineered features "
                f"({families.loc['Softmax + 13 engineered features', 'mean_ap']:.3f})"
                " lower the score: the signal is close to additive in activity "
                "and tenure.",
                f"**Every model beats no model** (AP {comparison.baseline_ap:.3f}, "
                "the churn rate) by a wide margin, and the best ones stop at the "
                "same ceiling: the limit is the data, not the algorithm.",
            ],
        )
    table = families.rename(
        columns={
            "notebook": "notebook",
            "settings": "selected settings",
            "mean_ap": "mean AP",
            "gap_to_softmax": "gap to softmax",
            "sd_of_gap": "sd of gap",
            "folds_better_than_softmax": "folds better than softmax",
            "reference_mean_ap": "scikit-learn, same settings",
        }
    )
    st.dataframe(
        table.style.format(
            {
                "mean AP": "{:.4f}",
                "gap to softmax": "{:+.4f}",
                "sd of gap": "{:.4f}",
                "scikit-learn, same settings": lambda value: (
                    "-" if value != value else f"{value:.4f}"
                ),
            }
        ),
        width="stretch",
    )
    st.markdown(
        "**Built from scratch, checked against scikit-learn.** Every student model "
        "above is this project's own NumPy code. Where the notebooks ran "
        "scikit-learn with identical settings, the two agree to the fourth "
        "decimal for k-nearest neighbors, the tree, and boosting, and within "
        "0.001 AP for the forest and the SVM; scikit-learn's network lands within "
        "about 0.006 AP of the student network. The conclusions do not depend on "
        "the student code. k-nearest neighbors was tuned in notebook 02 on plain "
        "5-fold cross-validation, so its score here, on the shared 15 folds, "
        "differs slightly from the notebook's."
    )
    st.caption(
        f"Generated {comparison.generated_at} from commit "
        f"{comparison.source_revision[:7]} by `scripts/build_model_evidence.py`."
    )

st.markdown("---")
st.subheader("One look at the sealed test set")
performance = holdout_performance(loaded.test, threshold)
metrics = performance.metrics
ui.kpi_row(
    [
        (
            "Average precision",
            f"{metrics['average_precision']:.3f}",
            f"{metrics['lift']:.1f}x the {ui.percent(metrics['base_rate'])} churn "
            "rate that random outreach would achieve.",
        ),
        (
            f"Precision at {threshold:.2f}",
            ui.percent(metrics["precision_at_threshold"], 0),
            "Share of contacted users who churned.",
        ),
        (
            f"Recall at {threshold:.2f}",
            ui.percent(metrics["recall_at_threshold"], 0),
            "Share of churners who were contacted.",
        ),
        (
            "Brier score",
            f"{metrics['brier_score']:.3f}",
            f"Lower is better; predicting the churn rate for everyone scores "
            f"{metrics['brier_score_no_skill']:.3f}.",
        ),
    ]
)
pr, calibration = st.columns(2)
with pr:
    st.markdown("**Precision-recall curve**")
    st.plotly_chart(
        figures.pr_curve_figure(
            performance.pr_curve,
            metrics["base_rate"],
            threshold,
            metrics["average_precision"],
        ),
        width="stretch",
    )
    st.markdown(
        "Moving right contacts more users and reaches more churners, at the cost "
        "of more contacts who would have stayed. The orange dot is the frozen "
        "threshold."
    )
with calibration:
    st.markdown("**Calibration**")
    st.plotly_chart(
        figures.calibration_figure(performance.calibration), width="stretch"
    )
    st.markdown(
        "Points near the diagonal mean a predicted 30% really churns about 30% "
        "of the time. That is what lets the Outreach Planner price a campaign "
        "from probabilities alone."
    )
matrix, reading = st.columns([1.2, 1.8])
with matrix:
    st.markdown("**Decisions at the threshold**")
    st.plotly_chart(figures.confusion_figure(performance.confusion), width="stretch")
with reading:
    confusion = performance.confusion
    test = loaded.test
    churners = test[test["churned"] == 1]
    missed = churners[~churners["flagged_for_outreach"]]
    reached = churners[churners["flagged_for_outreach"]]
    ui.pm_note(
        "How to read this",
        [
            f"**{confusion.loc['Churned', 'Contacted']:,} churners contacted:** the "
            "users outreach can still save.",
            f"**{confusion.loc['Retained', 'Contacted']:,} contacts to users who "
            "stayed:** the cost of casting a wide net, worth paying while a "
            "contact is cheap.",
            f"**{confusion.loc['Churned', 'Not contacted']:,} churners missed:** "
            f"{ui.percent((missed['activity_days'] >= 10).mean(), 0)} of them "
            "opened the app on 10 or more days (median "
            f"{missed['activity_days'].median():.0f}, against "
            f"{reached['activity_days'].median():.0f} for the churners reached). "
            "Nothing in this month's usage gives them away.",
            "The test set was opened once, in notebook 08, after the model and "
            "threshold were frozen; these numbers match the model card.",
        ],
    )
