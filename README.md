# Deep Learning

Lab exercises from the *Deep Learning* course: eleven exercises covering fully connected networks, CNNs, transfer learning, autoencoders, RNNs, word embeddings, attention, transformers, object detection and time series forecasting, plus two semester projects. The exercises build on the course notebooks in [rasvob/VSB-FEI-Deep-Learning-Exercises](https://github.com/rasvob/VSB-FEI-Deep-Learning-Exercises).

## Contents

| # | Exercise | Topic | Data | Key techniques |
|---|----------|-------|------|----------------|
| 0 | [dl00.ipynb](tasks/dl00.ipynb) | GPU check | – | Checks that TensorFlow and PyTorch see the GPU |
| 1 | [dl01.ipynb](tasks/dl01.ipynb) | Fully connected networks | MNIST | Keras basics, validation strategies, model complexity, checkpoints, comparison with scikit-learn |
| 2 | [dl02.ipynb](tasks/dl02.ipynb) | Regression | Auto MPG | Preprocessing, normalization layer, ANN regression, MAE/MSE/R² |
| 3 | [dl03.ipynb](tasks/dl03.ipynb) | CNN | CIFAR-10, MNIST, Fashion-MNIST | Convolution, padding, pooling, batch normalization, data augmentation, `image_dataset_from_directory` |
| 4 | [dl04.ipynb](tasks/dl04.ipynb) | Transfer learning and 1D CNN | CIFAR-10, FordA | ResNet50, VGG19, MobileNetV2, fine-tuning, time series classification with 1D convolutions |
| 5 | [dl05.ipynb](tasks/dl05.ipynb) | Autoencoders | MNIST | Convolutional autoencoder, denoising, variational autoencoder, TensorFlow and PyTorch |
| 6 | [dl06.ipynb](tasks/dl06.ipynb) | RNN for sentiment analysis | Twitter sentiment, GloVe | Text cleaning, tokenization, `TextVectorization`, LSTM/GRU, bidirectional RNN, pretrained embeddings |
| 7 | [dl07.ipynb](tasks/dl07.ipynb) | Word embeddings and text generation | Harry Potter book 1, GloVe | Word2Vec skip-gram, negative sampling, embedding similarity, character-level RNN text generation |
| 8 | [dl08.ipynb](tasks/dl08.ipynb) | Attention | Synthetic Find-Max task, Yelp reviews | Attention layer, custom Bahdanau and Luong attention, attention visualization |
| 9 | [dl09.ipynb](tasks/dl09.ipynb) | Transformers | GLUE (CoLA), IMDb | Hugging Face tokenizers and models, fine-tuning DistilBERT, pipelines |
| 10 | [dl10.ipynb](tasks/dl10.ipynb) | Object localization and detection | Synthetic shapes, COCO-style YOLO data | Bounding box regression, IoU, YOLOv8 inference on images and video, fine-tuning, ONNX export |
| 11 | [dl11.ipynb](tasks/dl11.ipynb) | Time series forecasting | Natural gas consumption | Endogenous and exogenous variables, sliding windows, 1D CNN, LSTM, MAE/RMSE/R² |

## Projects

| Project | Topic | Data | Key techniques |
|---------|-------|------|----------------|
| [projects/image_cls.ipynb](projects/image_cls.ipynb) | Traffic sign classification | GTSRB | Lazy-loading PyTorch dataset, augmentation, custom CNN, MobileNetV3 transfer learning, accuracy and F1 |
| [projects/text_cls.ipynb](projects/text_cls.ipynb) | News category classification | News Category Dataset, GloVe | NLTK tokenization, RNN with GloVe embeddings, fine-tuning BERT-tiny, accuracy and F1 |

## Project layout

```
.
├── tasks/
│   ├── dl00.ipynb … dl11.ipynb
│   ├── coco128.yaml        # YOLO dataset config for dl10
│   ├── .data/              # downloaded data (not in the repo)
│   └── .tmp/               # checkpoints written while training (not in the repo)
├── projects/
│   ├── image_cls.ipynb
│   ├── text_cls.ipynb
│   ├── .data/              # project datasets (not in the repo)
│   └── .tmp/
└── requirements.txt
```

## Setup

```bash
python3 -m venv .pyenv
source .pyenv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Tested with Python 3.13. PyTorch is installed from the CUDA 12.8 wheel index and TensorFlow with its CUDA extra on Linux. Plotting models in dl07 also needs Graphviz installed on the system.

Run each notebook from its own folder (`tasks/` or `projects/`), since they use relative paths to `.data/` and `.tmp/`.

## Data

No data is stored in the repo. Most exercises download their data when run. The projects need their datasets downloaded by hand.

### Downloaded automatically

| Exercise | Dataset | Source |
|----------|---------|--------|
| dl01, dl03, dl05 | MNIST | `tf.keras.datasets.mnist`, `torchvision.datasets.MNIST` (dl05 saves it to `.data/`) |
| dl03 | Fashion-MNIST | `tf.keras.datasets.fashion_mnist` |
| dl03, dl04 | CIFAR-10 | `tf.keras.datasets.cifar10` |
| dl02 | Auto MPG | [course repo](https://github.com/rasvob/VSB-FEI-Deep-Learning-Exercises/blob/main/datasets/auto-mpg.csv), originally from [UCI](https://archive.ics.uci.edu/dataset/9/auto+mpg) |
| dl04 | FordA | [course repo](https://github.com/rasvob/VSB-FEI-Deep-Learning-Exercises/tree/main/datasets) (`FordA_TRAIN.feather`, `FordA_TEST.feather`), originally from [timeseriesclassification.com](https://www.timeseriesclassification.com/description.php?Dataset=FordA) |
| dl06 | Twitter sentiment | [course repo](https://github.com/rasvob/VSB-FEI-Deep-Learning-Exercises/blob/main/datasets/train_tweets.csv) |
| dl06 | NLTK Punkt, TextBlob corpora | downloaded to `.data/nltk/` |
| dl06, dl07 | GloVe 6B | [Stanford NLP](https://nlp.stanford.edu/projects/glove/) (`glove.6B.zip`), extracted to `.data/glove/` |
| dl07 | Harry Potter and the Philosopher's Stone (text) | [course repo](https://github.com/rasvob/VSB-FEI-Deep-Learning-Exercises/blob/main/datasets/hp1.txt) |
| dl08 | Yelp reviews | [course repo](https://github.com/rasvob/VSB-FEI-Deep-Learning-Exercises/blob/main/datasets/yelp_labelled.txt), originally the [UCI Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences) |
| dl09 | GLUE CoLA, IMDb | Hugging Face Hub: [`glue`](https://huggingface.co/datasets/nyu-mll/glue), [`imdb`](https://huggingface.co/datasets/stanfordnlp/imdb) |
| dl09 | Pretrained models | Hugging Face Hub: `distilbert-base-uncased`, `distilbert-base-cased`, `textattack/bert-base-uncased-imdb` |
| dl10 | Test image, video, YOLO training data | [course repo](https://github.com/rasvob/VSB-FEI-Deep-Learning-Exercises) (`misc/bus.jpg`, release `v0.0.01`: `video_cut.mkv`, `yolo_data.zip`), saved to `.data/yolo_task/` |
| dl10 | YOLOv8 weights | downloaded by Ultralytics (`yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`) |
| dl11 | Natural gas consumption (preprocessed) | [course repo](https://github.com/rasvob/VSB-FEI-Deep-Learning-Exercises/blob/main/datasets/ppnet_metar_v8.csv), raw data from [ai.vsb.cz](https://ai.vsb.cz/natural-gas-forecasting) |

The synthetic data for dl08 (Find-Max) and dl10 (shapes for localization) is generated in the notebooks.

### Downloaded by hand (projects)

| Project | Dataset | Source | Expected location |
|---------|---------|--------|-------------------|
| image_cls | German Traffic Sign Recognition Benchmark (GTSRB) | [Kaggle](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign) | `projects/.data/image/` with `Train.csv`, `Test.csv`, `Train/`, `Test/` |
| text_cls | News Category Dataset v3 | [Kaggle](https://www.kaggle.com/datasets/rmisra/news-category-dataset) | `projects/.data/text/dataset.json` (renamed from `News_Category_Dataset_v3.json`) |
| text_cls | GloVe 6B, 100d | [Stanford NLP](https://nlp.stanford.edu/projects/glove/) | `projects/.data/text/glove.6B.100d.txt` |

The pretrained models for the projects (MobileNetV3 Small weights from torchvision, `prajjwal1/bert-tiny` from Hugging Face) are downloaded automatically.
