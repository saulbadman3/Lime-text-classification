# Explaining a text classifier with LIME

[View the notebook](FB-31_Yakovchuk_Oleksandr_LIME.ipynb)

[Open in Google Colab](https://colab.research.google.com/github/saulbadman3/Lime-text-classification/blob/main/FB-31_Yakovchuk_Oleksandr_LIME.ipynb)

How much can a message header tell a classifier about the discussion group a post came from? In this experiment, a random forest correctly classified **91.07%** of complete posts. Removing the headers changed **95 of 717 predictions** and reduced accuracy to **78.10%**. Training a second model on posts without headers brought accuracy back to **88.70%** on the same header-free test set.

This notebook reproduces the [two-class text example from the LIME authors](https://github.com/marcotcr/lime/blob/fd7eb2e6f760619c29fca0187c07b82157601b32/doc/notebooks/Lime%20-%20basic%20usage%2C%20two%20class%20case.ipynb). It extends the example in two ways. First, it checks each word in a LIME explanation by editing the original message and measuring the change in the prediction. Then it tests whether the pattern seen in one message matters across the test set.

## Run the notebook

### Google Colab

Open the [notebook in Colab](https://colab.research.google.com/github/saulbadman3/Lime-text-classification/blob/main/FB-31_Yakovchuk_Oleksandr_LIME.ipynb) and select **Runtime → Run all**. You can also upload the `.ipynb` file directly. The notebook downloads the source code and data it needs, so you can run it without mounting Google Drive.

### Local JupyterLab

Run these commands in a terminal with Python and Git available. A virtual environment keeps the dependencies separate from your other projects.

```bash
git clone https://github.com/saulbadman3/Lime-text-classification.git
cd Lime-text-classification
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux. Then install the dependencies and start JupyterLab.

```bash
python -m pip install jupyterlab ipykernel numpy scipy pandas matplotlib scikit-learn
python -m jupyterlab
```

Open `FB-31_Yakovchuk_Oleksandr_LIME.ipynb` and select **Run → Run All Cells**. The saved notebook also contains the tables and plots from the reference run.

### What happens on the first run

- The first code cell looks for the LIME text modules in `lime-source/`. If any required module is missing, it downloads [the pinned LIME revision](https://github.com/marcotcr/lime/tree/fd7eb2e6f760619c29fca0187c07b82157601b32) from GitHub and copies only missing files. Existing local edits are preserved.
- The notebook imports LIME from that directory. If the kernel already loaded a different copy, restart the kernel and run all cells from the top. A separate `pip install lime` is unnecessary.
- Scikit-learn downloads **20 Newsgroups** through `fetch_20newsgroups` and caches it locally. The first run needs internet access. A fresh Colab runtime may download both the source and the dataset again.

## Data and classifier

The target is the newsgroup where each message appeared. Class `0` represents `alt.atheism` and class `1` represents `soc.religion.christian`. These labels describe the discussion groups, so a prediction says nothing definitive about the author's personal beliefs.

The notebook keeps the original split of **1,079 training messages** and **717 test messages**. It fits two components in sequence.

1. **TF-IDF vectorizer.** `TfidfVectorizer(lowercase=False)` learns a vocabulary of 23,035 features from the complete training posts. It preserves case, so `Posting` and `posting` can be separate features. Each weight reflects how often a term appears in a message and how common it is across the training set.
2. **Random forest.** A `RandomForestClassifier` with 500 trees learns from these vectors. The notebook combines the fitted vectorizer and forest into a pipeline so LIME can pass in raw text and receive a probability for each class.

## How LIME explains message 83

LIME stands for *Local Interpretable Model-agnostic Explanations*. The method asks how a classifier's prediction changes around one input. It can do this using the classifier's predictions without inspecting the individual decision trees.

The message at test index `83` belongs to `alt.atheism`. The forest correctly predicts class `0`, assigning **42.0%** probability to class `1`. The notebook deliberately explains class `1` throughout, so the direction of every change has the same meaning.

1. [`lime_text.py`](https://github.com/marcotcr/lime/blob/fd7eb2e6f760619c29fca0187c07b82157601b32/lime/lime_text.py) generates 5,000 samples, including the original post. Each sample has a binary mask recording which words remain.
2. The pipeline predicts the class probabilities for each sample. LIME gives more weight to masks closer to the original mask by cosine distance.
3. [`lime_base.py`](https://github.com/marcotcr/lime/blob/fd7eb2e6f760619c29fca0187c07b82157601b32/lime/lime_base.py) selects six words by forward selection and fits a weighted Ridge regression. Each coefficient estimates how the presence of that word affects the local estimate of the class 1 probability.

The local regression achieved a weighted **R² of 0.9871**. This measures how closely it followed the forest's probabilities on the sampled variations of this message. The forest's test accuracy is a separate measure of how often it predicted the correct group.

## Checking the explanation

### What happens if two header features are set to zero?

The two largest coefficients in magnitude belong to `Posting` (−0.1564) and `Host` (−0.1430). Both lower the local estimate for class 1 when present. Removing their contributions gives an estimated increase of **0.1564 + 0.1430 = 0.2994**, or about **29.9 percentage points**.

Following the original demo, the notebook sets those two entries to zero in a copy of the TF-IDF vector. It leaves every other weight unchanged. The forest's probability for class 1 rises from **42.0% to 69.4%**, an increase of **27.4 percentage points**. This flips a correct prediction to an incorrect one.

### What happens if a word is removed from the text?

The notebook adds `check_word_removals` to `LimeTextExplainer` for the current session if the method is missing. It creates one edited message per selected word, removes all occurrences of that word, and sends the original and all six edits through the pipeline in one batch.

For each edit, the **estimated change** is the negative of the LIME coefficient. The **measured change** is the new class 1 probability minus the original probability. All values below are in percentage points.

| Word removed | Estimated change | Measured change | Absolute error |
| --- | ---: | ---: | ---: |
| `Posting` | +15.64 | +15.00 | 0.64 |
| `Host` | +14.30 | +13.20 | 1.10 |
| `NNTP` | +9.93 | +8.60 | 1.33 |
| `edu` | +4.46 | +4.40 | 0.06 |
| `University` | −1.21 | −0.80 | 0.41 |
| `post` | +1.00 | +1.00 | 0.00 |

LIME predicted the direction of all six changes. The mean absolute error was **0.59 percentage points** for this message.

The two checks answer different questions. Editing the raw text makes the vectorizer recompute and normalize the entire vector, which can change the weights of the remaining words. Zeroing two entries keeps those weights fixed. The forest can also respond to combinations of features, so adding two individual effects need not reproduce the joint effect.

## Testing the role of headers across the dataset

The notebook loads the same split again with `remove=('headers',)` and checks that the filenames and labels remain in the same order. It then fits a new vectorizer and a second forest on the message bodies, keeping the forest settings fixed.

| Training input | Test input | Correct predictions | Accuracy | F1 for class 1 | Macro F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Full posts | Full posts | 653 / 717 | 91.07% | 0.9252 | 0.9073 |
| Full posts | Bodies only | 560 / 717 | 78.10% | 0.8349 | 0.7549 |
| Bodies only | Bodies only | 636 / 717 | 88.70% | 0.9066 | 0.8819 |

**Accuracy** is the fraction of correctly classified messages. **F1 for class 1** combines precision and recall for `soc.religion.christian`. **Macro F1** averages the two class-specific F1 scores, giving both groups equal weight.

Compare the first two rows to see what happens when headers disappear at prediction time. The same forest changed 95 predictions and made 93 fewer correct predictions overall.

Compare the last two rows to evaluate retraining. Both models received the same header-free test messages. Training on matching input improved accuracy by **10.60 percentage points**, equivalent to **76 additional correct predictions**.

## Reproducibility and limits

The saved run used `SEED = 37` for both forests and LIME, with Python 3.15.0 and scikit-learn 1.9.1. Results may vary with library versions or a modified local copy of LIME.

The word-removal check covers one message. The header experiment covers the full test split, but both splits come from the same collection. A useful next step would be to hold out entire authors or discussion threads and repeat the experiment with several seeds. That would help distinguish topic-related patterns from recurring names, quoted passages and formatting.

## Paper and original implementation

Marco Tulio Ribeiro, Sameer Singh and Carlos Guestrin introduced LIME in [“Why Should I Trust You?” Explaining the Predictions of Any Classifier](https://arxiv.org/abs/1602.04938) (KDD 2016). [Section 6.2](https://arxiv.org/pdf/1602.04938) motivates the experiment by showing how features tied to a data source can affect performance on a different source. The paper uses an SVM in that comparison. This notebook follows the authors' [random forest demo](https://github.com/marcotcr/lime/blob/fd7eb2e6f760619c29fca0187c07b82157601b32/doc/notebooks/Lime%20-%20basic%20usage%2C%20two%20class%20case.ipynb) and studies the effect of removing message headers within 20 Newsgroups.
