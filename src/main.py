# =============================================================================
# MLflow experiment tracking: Random Forest on the Wine dataset
#
# Flow: load data -> split -> set up MLflow -> train -> evaluate
#       -> log metrics, params, plot, tags and model
#
# Before running: start the server with `mlflow ui` from the MLFlow_Learning
# folder and keep it running. Then run `python src/main.py` from the same folder.
# =============================================================================

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
import mlflow                # Core library: experiments, runs, logging
import mlflow.sklearn        # scikit-learn support: saving/loading sklearn models
from sklearn.datasets import load_wine                  # Built-in dataset, no download needed
from sklearn.ensemble import RandomForestClassifier     # The model we train
from sklearn.model_selection import train_test_split    # Splits data into train and test parts
from sklearn.metrics import accuracy_score, confusion_matrix  # Ways to measure the model
import matplotlib.pyplot as plt   # Creates and saves figures
import seaborn as sns             # Draws nicer charts (here: the heatmap) on top of matplotlib


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
# X = features (178 wines x 13 chemical measurements), y = wine class (0, 1 or 2).
# return_X_y=True gives the two arrays directly instead of a dictionary-like object.
X, y = load_wine(return_X_y=True)

# Why split: the model must be tested on data it has never seen, otherwise the
# score only shows how well it memorised.
# test_size=0.10   -> 10% (18 rows) for testing, 90% (160 rows) for training.
# random_state=42  -> same split on every run, so runs can be compared fairly.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.10, random_state=42)

# ---------------------------------------------------------------------------
# Hyperparameters (settings we choose, not learned by the model)
# Kept in variables so the same value is used for training AND for logging.
# Change these, rerun, and compare the runs in the MLflow UI.
# ---------------------------------------------------------------------------
max_depth = 10       # How deep each tree may grow. Too deep can overfit.
n_estimators=20      # Number of trees in the forest. More = steadier but slower.

# ---------------------------------------------------------------------------
# MLflow setup
# ---------------------------------------------------------------------------
# Send everything to the running MLflow server. Without this, the script writes
# straight to a local mlflow.db, and saving files (artifacts) failed here because
# the experiment stores them through the server.
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# An experiment is a named group of runs. It is used if present and created if not.
# Alternative: pass experiment_id to mlflow.start_run().
mlflow.set_experiment("MLflow_Learning")

# ---------------------------------------------------------------------------
# A "run" is one execution of the training code. Everything logged inside this
# block belongs to that run. The `with` closes the run automatically and marks
# it FAILED if an error happens.
# ---------------------------------------------------------------------------
with mlflow.start_run():
    # --- Train ---------------------------------------------------------------
    # A random forest trains many decision trees on random samples of the data
    # and lets them vote. random_state=42 makes the result repeatable.
    rf = RandomForestClassifier(max_depth=max_depth, n_estimators=n_estimators,random_state=42)
    rf.fit(X_train, y_train)     # Learn patterns from the training data only

    # --- Evaluate ------------------------------------------------------------
    y_pred = rf.predict(X_test)                # Predict classes for the unseen rows
    accuracy= accuracy_score(y_test,y_pred)    # Fraction predicted correctly (0 to 1)

    # --- Log numbers ---------------------------------------------------------
    # Metric = a result you measure. Param = an input you chose.
    # Logging both lets you see which settings gave which score.
    mlflow.log_metric("accuracy",accuracy)
    mlflow.log_param("max_depth",max_depth)
    mlflow.log_param("n_estimators",n_estimators)

    # --- Confusion matrix ----------------------------------------------------
    # Accuracy says HOW MANY were wrong; the confusion matrix says WHICH classes
    # were mixed up. Rows = true class, columns = predicted class.
    # Numbers on the diagonal are correct predictions.
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))   # fig = whole image, ax = plotting area (size in inches)
    sns.heatmap(
        cm,
        annot=True,                 # Write the count inside each cell
        fmt="d",                    # Show counts as whole numbers
        cmap="Blues",               # Darker blue = larger count
        xticklabels=rf.classes_,    # Class names on the x axis
        yticklabels=rf.classes_,    # Class names on the y axis
        ax=ax,                      # Draw on our plotting area
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix")

    # --- Log the plot as an artifact -----------------------------------------
    # Artifact = any file attached to a run (images, models, scripts...).
    # log_artifact needs a file on disk, so save the image first.
    fig.savefig("confusion_matrix.png")
    mlflow.log_artifact("confusion_matrix.png")   # One file. log_artifacts(folder) logs a whole folder.
    plt.close(fig)                                # Free the memory used by the figure

    # Optional: attach this script too, to know which code produced the run.
    # Use the singular log_artifact, because __file__ is a file, not a folder.
    #mlflow.log_artifact(__file__)

    # --- Tags ----------------------------------------------------------------
    # Free-form labels used to search and filter runs in the UI.
    mlflow.set_tags({"Author" : "Bipin", "Project" : "MLFLOW Learning"})

    # --- Log the model -------------------------------------------------------
    # Saves the trained model so it can be reloaded later without retraining
    # (log_model saves, load_model reads back).
    # skops_trusted_types: MLflow saves with "skops", which refuses types it does
    # not trust by default. Random forests use this tree type; it is safe here
    # because we trained the model ourselves.
    mlflow.sklearn.log_model(rf, name="Random_Forest_Classifier_Model", skops_trusted_types=["sklearn.tree._tree.Tree"])

    print(f"Accuracy is {accuracy}")
