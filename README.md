# IMDB with Transformer vs. RNN


This is training, comparison and visualisation of RNN(GRU) model and Transformer on IMDB Review data. The models will train to decide wheather the review is about positive or negative. 

With the current training on dataset, both models perform ~90% accuracy with transformer is a little outperformed the RNN(GRU).

The words are tokenised with spacy - en_core_web_sm.

The code is resumable on any condition with flags.

### How to run

Manually download the dataset from `https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews`

or just run the following command

`curl -fsSLo imdb.zip https://www.kaggle.com/api/v1/datasets/download/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews && unzip imdb.zip && rm imdb.zip`

#### Using `uv`
```
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
uv run python main.py
```

### Using `pip`
```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python main.py
```

### Flags

| Flags                  | Detail                     |
| ---------------------- | -------------------------- |
| `--sample_size`        | The sample size of the run |
| `--resume_rnn`         | Resume the RNN model run   |
| `--resume_transformer` | Reume the transformer run  |