# Case-study notebooks

Each notebook is one complete investigation that answers one question. Each
can be read on its own: it states the question, describes its data (source,
features, split), explains the mathematics, imports the models from
`dsm_project`, evaluates them with defined metrics, and ends with
limitations and a conclusion. Every code cell has comments explaining what it
does and why.

| Notebook | Question | Algorithms (mine) | Data |
| --- | --- | --- | --- |
| [01](01-wine-cultivar-softmax-vs-knn.ipynb) | Warm-up: do my logistic (softmax) regression and k-NN match scikit-learn on clean data? | Logistic (softmax) regression, k-NN | UCI Wine |
| [02](02-waze-churn-softmax-vs-knn.ipynb) | How well can a transparent model rank Waze users by churn risk? | Logistic (softmax) regression, k-NN | Waze |
| [03](03-waze-churn-decision-tree.ipynb) | Do decision rules find churn structure that a linear score misses? | Classification tree | Waze |
| [04](04-waze-churn-ensembles.ipynb) | Do random forests or gradient boosting beat a single tree and the linear baseline? | Random forest, gradient boosting (regression trees as base learners) | Waze |
| [05](05-waze-engineered-features.ipynb) | Do behavior features from my earlier analysis help find churners? | Logistic (softmax) regression, gradient boosting | Waze |
| [06](06-waze-user-segments.ipynb) | Are there natural user segments, found without the churn label? | k-means, PCA | Waze |
| [07](07-waze-churn-svm-neural-network.ipynb) | Does a margin-based model or a neural network find churners the others miss? | Linear SVM, neural network | Waze |
| [08](08-waze-churn-model-selection.ipynb) | Which model goes to the product manager, and how does it do on the sealed test set? | Logistic (softmax) regression, gradient boosting, neural network | Waze |
| [09](09-california-housing-linear-regression-and-trees.ipynb) | What sets a district's home value, and is the relationship linear? | Linear regression (and ridge), regression tree, random forest regressor | California housing |
| [10](10-waze-unusual-users-dbscan.ipynb) | Which users don't fit any usage pattern, and are they at higher risk? | DBSCAN (with PCA and k-means for comparison) | Waze |

## Running them

```bash
uv sync --locked
uv run python scripts/setup_project.py   # registers the "DSM Project" Jupyter kernel
uv run jupyter lab                       # or open the notebooks in VS Code
```

Select the **DSM Project** kernel and run a notebook from top to bottom.
Notebooks find the project root on their own, so they work from any working
directory inside the repository.

**Data.** Notebook 01 uses data bundled with scikit-learn. Notebook 09
downloads the California housing data with
`uv run python scripts/download_california_housing.py`. The Waze notebooks
need the Kaggle CSV at `data/local/waze_dataset.csv`; see
[`data/README.md`](../data/README.md). Notebooks that need a file that is
missing declare it in their metadata, and the test suite skips them instead of
failing.

**Testing.** `uv run pytest -q tests/test_notebooks.py` executes every notebook
in a fresh kernel and checks its structure (title, markdown and code cells,
imports from `dsm_project`, balanced math delimiters). CI runs the same tests
on every pull request.

The notebooks follow the course's
[case-study standard](../docs/course/NOTEBOOK_CASE_STUDY_STANDARD.md).
