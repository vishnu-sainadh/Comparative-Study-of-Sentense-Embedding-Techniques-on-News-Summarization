# 📰 Comparative Study of Sentence Embedding Techniques on News Summarization

An extractive news summarizer built on **LexRank**, driven by five different sentence-embedding models and benchmarked head to head with ROUGE. Across the BBC News dataset, **LaBSE ranks best on every ROUGE metric** (ROUGE-1, ROUGE-2, and ROUGE-L).

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![sentence-transformers](https://img.shields.io/badge/sentence--transformers-FFD21E)
![TensorFlow Hub](https://img.shields.io/badge/TensorFlow%20Hub-FF6F00?logo=tensorflow&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-154F5B)
![License](https://img.shields.io/badge/License-MIT-green)

![ROUGE F1 by sentence-embedding model](assets/rouge_comparison.png)

> Every model uses the same LexRank pipeline. Only the sentence embedding changes, so the ROUGE differences isolate the effect of the embedding itself. LaBSE (outlined) comes out ahead on all three metrics.

## Overview

Extractive summarization builds a summary by selecting the most important sentences from a document rather than generating new text. This project frames that selection as a graph-ranking problem: each sentence becomes a node, sentence-to-sentence similarity forms the edges, and **LexRank** scores each sentence by its graph centrality. The catch is that the whole thing depends on how you turn a sentence into a vector, so this study fixes the LexRank pipeline and swaps in five different sentence-embedding models to see which one produces the best summaries on the **BBC News** dataset.

## Results

All five embedders were evaluated on 2,225 articles against their human-written extractive summaries, using ROUGE F1. Best score in each column is bold.

| Sentence embedding | ROUGE-1 | ROUGE-2 | ROUGE-L |
| --- | --- | --- | --- |
| Universal Sentence Encoder (USE) | 0.5434 | 0.4441 | 0.5377 |
| MiniLM | 0.5315 | 0.4303 | 0.5252 |
| Sentence-BERT | 0.5218 | 0.4086 | 0.5127 |
| MPNet | 0.5323 | 0.4284 | 0.5252 |
| **LaBSE** | **0.5558** | **0.4553** | **0.5501** |

**LaBSE wins on all three ROUGE metrics, with USE a consistent second.** LaBSE's multilingual, translation-aligned training seems to give it the sharpest sense of which sentences carry the article's core meaning.

Against prior graph-based summarizers, LaBSE + LexRank reaches the **highest precision** of the three (0.821, vs 0.760 for GloVe + TextRank and 0.605 for a KNN approach), while landing close on ROUGE-1 F1. In other words, the sentences it selects are highly on-target, and it trades a little recall for that precision.

## How It Works

```mermaid
flowchart TD
    A[BBC News article + human summary] --> B[Preprocess<br/>lowercase, strip special chars,<br/>remove stopwords]
    B --> C[Split into sentences]
    C --> D{Sentence embedding}
    D --> E[USE]
    D --> F[Sentence-BERT]
    D --> G[MPNet]
    D --> H[MiniLM]
    D --> I[LaBSE]
    E & F & G & H & I --> J[Cosine similarity matrix<br/>between all sentences]
    J --> K[LexRank<br/>degree-centrality scores]
    K --> L[Select top-ranked sentences<br/>as the summary]
    L --> M[ROUGE-1 / 2 / L<br/>vs human summary]
```

**LexRank** is an unsupervised, graph-based ranker: it builds a similarity graph over the sentences of a document and treats a sentence as important if it is similar to many other important sentences (the same eigenvector-centrality idea behind PageRank). No training and no labels are needed. The only thing that changes between the five runs is how each sentence is embedded before the similarity graph is built.

The five embedders:
- **Universal Sentence Encoder (USE)**: Google's general-purpose sentence encoder producing high-dimensional vectors.
- **Sentence-BERT (SBERT)**: BERT fine-tuned with Siamese/triplet networks for semantically meaningful sentence vectors.
- **MPNet** (`all-mpnet-base-v2`): combines masked and permuted language modeling; strong all-round embeddings.
- **MiniLM** (`all-MiniLM-L6-v2`): a distilled, lightweight model mapping text to a 384-dim space; the fastest here.
- **LaBSE**: language-agnostic BERT sentence embeddings trained on translation pairs across 100+ languages.

## Tech Stack

- **Language**: Python
- **Embeddings**: sentence-transformers (SBERT, MPNet, MiniLM, LaBSE), TensorFlow Hub (USE)
- **Summarization**: LexRank (degree-centrality on a cosine-similarity graph, via NumPy / SciPy)
- **NLP utilities**: NLTK (tokenization, stopwords)
- **Evaluation**: ROUGE via `sumeval`
- **Data / plotting**: pandas, Matplotlib
- **Environment**: Jupyter Notebook, Google Colab

## Repository Structure

```
Comparative-Study-of-Sentence-Embedding-Techniques-on-News-Summarization/
├── notebooks/
│   └── News_Summarization.ipynb   # full pipeline: preprocessing, 5 embedders, LexRank, ROUGE
├── docs/
│   ├── Report.pdf                 # full project report
│   └── Poster.pptx                # project poster
├── assets/                        # figures used in this README
├── README.md
├── LICENSE
└── requirements.txt
```

## Dataset

**BBC News Summary** (Kaggle). 2,225 BBC news articles from 2004-2005, each paired with a human-written extractive summary, across five domains.

| Domain | Articles | Avg sentences / article | Avg sentences / summary |
| --- | --- | --- | --- |
| Business | 510 | 16 | 2 |
| Entertainment | 386 | 16 | 2 |
| Politics | 417 | 21 | 2 |
| Sport | 511 | 17 | 3 |
| Tech | 401 | 24 | 2 |
| **Total** | **2,225** | **19** | **2** |

The dataset is not committed to this repository. Download it from Kaggle ([BBC News Summary](https://www.kaggle.com/datasets/pariza/bbc-news-summary)) and point the notebook's data path at your own copy.

## Running the Project

The project is a single Jupyter notebook, originally run in Google Colab.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vishnu-sainadh/Comparative-Study-of-Sentense-Embedding-Techniques-on-News-Summarization/blob/main/notebooks/News_Summarization.ipynb)

1. Open the notebook in Colab (badge above) or Jupyter.
2. Install dependencies: `pip install -r requirements.txt`.
3. Download the BBC News Summary dataset from Kaggle and update the data path near the top of the notebook to point at your copy (it was originally read from a Google Drive path).
4. Run the cells to embed, summarize, and score each of the five models.

> Note: the embedding models (USE, SBERT, MPNet, MiniLM, LaBSE) are downloaded on first use, so the first run needs an internet connection and a few minutes.

## Acknowledgments

Full write-up and poster are in [`docs/`](docs/). The summarization method is LexRank, from Erkan and Radev, "LexRank: Graph-based Lexical Centrality as Salience in Text Summarization" (JAIR, 2004). ROUGE evaluation follows Lin, "ROUGE: A Package for Automatic Evaluation of Summaries" (2004).
