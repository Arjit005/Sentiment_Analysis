# Sentiment Analysis with Machine Learning

A Natural Language Processing (NLP) model built in Python that automatically classifies the sentiment of text (such as reviews or comments) as either **Positive** or **Negative**. 

This project utilizes advanced machine learning techniques, specifically the **Naive Bayes classification algorithm**, to calculate word probability and perform rapid log-likelihood analysis on massive amounts of language data.

Created and maintained by Dell.

## Key Features

- **Negation Handling:** Advanced feature engineering automatically detects inverted sequences (e.g., transforming `"not very good"` into `"not_very", "not_good"`), preventing the model from confusing negated positive terms as actual positive sentiment.
- **Mutual Information:** Intelligent feature pruning evaluates words using weighted mutual information formulas, keeping only the most meaningful terms (discarding overly rare or common unhelpful words).
- **SVM Integration:** Features a preparation script (`prepare_svm.py`) that flawlessly maps dataset word frequency into numerical vectors suited for alternative Support Vector Machine models.
- **Accuracy Metrics Evaluation:** Built-in validation suite (`metric.py`) that strictly calculates Precision, Recall, and total model Accuracy against the dataset.

## Prerequisites & Installation

The project relies on native Python 3 standard libraries to handle algorithms but requires the `matplotlib` mathematical plotting library if you run the visual charting functionality.

1. **Ensure Python 3 is installed** on your system.
2. **Install requirements:**
   ```bash
   pip install -r requirements.txt
   ```

## Dataset Setup

The models in this repository are designed to read the **IMDb Movie Reviews Dataset (aclImdb)**, widely regarded as the gold standard text corpus for NLP sentiment benchmarks. 

Before running training files, ensure you download the dataset and extract it directly into the project's root folder under the directory `/aclImdb/`. 

Your directory structure should look like this:
```text
sentiment-master/
├── aclImdb/
│   ├── train/
│   └── test/
├── info.py
├── pretrained.py
└── ...
```

## How To Run

There are multiple scripts available depending on what you are trying to accomplish:

- **`python info.py`**  
  Execute this to initially train the model on the IMDb directories. It loops through both positive and negative datasets, records word probabilities, filters the feature set, and visually plots testing metrics over varying feature lengths.
  
- **`python metric.py`**  
  Reads testing documents sequentially to test your actively trained model, dumping a final confusion matrix readout (Precision/Recall).
  
- **`python pretrained.py`**  
  An interactive file simulating the logic that handles raw string predictions. Run it to see manual string checks like `"This book was quite good"` printed with associated confidence weights.

- **`python prepare_svm.py`**  
  Processes the IMDB datasets and writes `.svmdata` files. Ideal if you plan to pipe the model's textual logic into external SVM classifiers.

## License
This project is open-source and available under the strictly permissible **MIT License**. Check the `LICENSE.txt` file for legal information.
