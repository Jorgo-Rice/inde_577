"""Support code for the Waze Retention Console, the Streamlit app in ``app/``.

Everything the app shows is computed here, so it can be tested without a
browser; only :mod:`dsm_project.console.ui` imports Streamlit.

- :mod:`~dsm_project.console.context`: load the users, the promoted bundle,
  and the scored test users.
- :mod:`~dsm_project.console.planner`: outreach plans, planned against
  realized value, and the contact list.
- :mod:`~dsm_project.console.explain`: exact per-feature explanations of a
  softmax score.
- :mod:`~dsm_project.console.segment_map`: the behavior map (student PCA)
  and unusual users (student DBSCAN).
- :mod:`~dsm_project.console.evidence`: the shared-fold model comparison
  and the one sealed-test evaluation.
- :mod:`~dsm_project.console.monitoring`: the churn API client, what-if
  batches, alert rules, and input drift.
- :mod:`~dsm_project.console.figures`: Plotly figures in the project's
  colors.
"""
