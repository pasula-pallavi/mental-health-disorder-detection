# Multimodal Mental Health Disorder Detection Using Reddit Posts

This repository contains a comprehensive deep learning pipeline designed to detect multi-class mental health disorders from social media data. The project builds a novel architecture combining linguistic semantics from text posts with underlying temporal metadata (posting cycles) using a **Cross-Modal Attention Mechanism (CAM)**.

---

## 📌 Project Overview
Traditional mental health screening from text focuses exclusively on natural language features. This project develops a dual-input architecture that integrates text sequences with chronological rhythm indicators (circadian markers, seasonality, weekend patterns) to distinguish between highly related psychological behaviors across **6 distinct mental health subreddits**.

### Key Highlights:
* **Dual-Branch Pipeline**: Captures long-range text semantics alongside numeric temporal arrays synchronously.
* **Custom Cross-Modal Attention**: Employs an attention network that dynamic scales text vectors against structural time-series sequences.
* **Rigorous Leakage Prevention**: Features strict sequential separation to guarantee data-integrity between localized splits.
* **High Performance**: Achieves a **74.15% Test Accuracy** overall across a heavily skewed real-world social context.

---

## 📁 Dataset & Clinical Mapping
The target problem spans across 6 diagnostic labels aggregated from distinct niche communities on Reddit:

| Subreddit Community / Target Class | Core Target Diagnostic Group |
| :--- | :--- |
| `r/Anxiety` | General & Acute Anxiety Indicators |
| `r/BPD` | Borderline Personality Disorder |
| `r/bipolar` | Bipolar Disorder Patterns |
| `r/depression` | Depressive Episodes & Mood Trajectories |
| `r/mentalillness` | Comorbid General Mental Illness Overviews |
| `r/schizophrenia` | Psychotic & Spectrum Level Cognitive Markers |

---

## 🛠️ Feature Engineering & Preprocessing

### 1. NLP Text Cleansing
* The `title` and `selftext` elements are concatenated into a unified string.
* Extraneous structures, URLs, and numeric characters are removed via custom regular expressions.
* Text vectors are lowercased, stripped of default English NLTK stop-words, and normalized via lemmatization.

### 2. Temporal Metadata Construction
Six distinctive numerical features are engineered directly out of the Epoch time parameters (`created_utc`):
* `month`, `day`, `hour`, `weekday`
* `is_working_hour`: Binary indicator tracking standard daily commitments (09:00 - 17:00).
* `is_weekend`: Binary flag identifying shifting activity profiles during rest-cycle windows.

---

## 🧠 Neural Network Architecture

The architecture utilizes the **Keras Functional API** to build a structured hybrid classifier:
1. **Linguistic Branch**: Passes a fixed 100-length sequence matrix into custom-trained continuous word embedding weights (**Word2Vec**), feeding a bidirectional LSTM (**BiLSTM**) sequence processor layer.
2. **Temporal Branch**: Standardizes numerical vectors via `MinMaxScaler` and translates patterns through a sequential dense LSTM pathway.
3. **Cross-Modal Attention (CAM)**: Evaluates structural context across branches by treating language elements as `Query ($Q$)` matrices and time vectors as `Keys ($K$)` and `Values ($V$)`.
4. **Classification Output**: Concatenates fused branch parameters into dense projection hidden layers optimized via a 6-way `Softmax` output.

---

## 📈 Model Performance & Metrics

The model was compiled with categorical cross-entropy loss, using the **RMSprop Optimizer** (Learning Rate = `0.0005`) with a batch allocation size of 128 over 30 training epochs.

### Final Evaluation Results
* **Test Accuracy**: **74.15%**
* **Test Loss**: **0.8025**

#### Detailed Classification Breakdown:
```text
               precision    recall  f1-score   support

      Anxiety       0.85      0.84      0.84     32597
          BPD       0.75      0.73      0.74     20477
      bipolar       0.72      0.61      0.66      9646
   depression       0.70      0.81      0.76     30118
mentalillness       0.37      0.26      0.31      6177
schizophrenia       0.64      0.55      0.59      4976

     accuracy                           0.74    103991
    macro avg       0.67      0.63      0.65    103991
 weighted avg       0.74      0.74      0.74    103991
