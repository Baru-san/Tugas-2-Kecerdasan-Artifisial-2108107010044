# Face Mask Detection with a CNN

A computer-vision project that classifies whether a person is wearing a face mask correctly,
wearing a mask incorrectly, or not wearing a mask. A small convolutional neural network is
trained with TensorFlow/Keras, and the repository includes the trained model, evaluation
plots, and the written report.

## Classes

The image dataset has three classes:

1. `memakai masker` — wearing a mask
2. `memakai masker dengan cara tidak benar` — wearing a mask incorrectly
3. `tidak memakai masker` — not wearing a mask

## Model and results

- Input images resized to **150 × 150** with pixel values rescaled to 0–1.
- Three convolutional blocks (32, 64, and 128 filters) with ReLU, L2 regularization, and
  max-pooling.
- Flatten, two dense layers (64 and 128 units), and a 3-class softmax output.
- Trained for **5 epochs** with Adam and categorical cross-entropy.
- Dataset split visible in the saved run: **1,500 training images** and **180 validation
  images**.
- Best validation accuracy recorded in the saved run: **92.78%** (epoch 5). The notebook also
  plots training/validation accuracy and loss curves.

The saved model is [`mask_classification.h5`](mask_classification.h5). Evaluation artifacts:

- [`accuracy.png`](accuracy.png)
- [`plot_training.png`](plot_training.png)
- [`tensorboard.png`](tensorboard.png)
- [`logs/`](logs/) — TensorBoard event files

## Report

- [`Laporan_2108107010044.pdf`](Laporan_2108107010044.pdf)
- [`Laporan_2108107010044.pptx`](Laporan_2108107010044.pptx)

## Run the notebook

The notebook expects an image dataset at `data/train` and `data/validation`, with one
subdirectory per class. The images themselves are not included in this repository.

```bash
pip install tensorflow numpy matplotlib pillow scipy jupyter
jupyter notebook behavior.ipynb
```

The notebook uses the legacy `keras.preprocessing.image` API, so Python 3.10 with a
TensorFlow 2.x version from the notebook's era is the safest environment.

## Project layout

```text
behavior.ipynb                         training, plots, and prediction function
mask_classification.h5                 saved Keras model
Laporan_2108107010044.pdf/.pptx        project report and slides
accuracy.png, plot_training.png        training artifacts
logs/fit/...                           TensorBoard logs
```

## Notes

- The model predicts which of the three mask-usage categories is present; it does not detect
  multiple people in a single image.
- The dataset and class folders need to be restored before re-running training.
- This is a course project; the report files contain the full write-up and methodology.
