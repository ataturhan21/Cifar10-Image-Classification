# CIFAR-10 image classification: recorded run

This is the real output of 1 command, `./start.sh`, run on the current code. It draws 40 small images, 1 flat colour per class, and runs the notebook's own loading and submission code on them.

**What it shows:** all 20 rows of `submission.csv` carry the right image number and the right class.

**What it does not show:** how well the neural network recognises real photos. A simple nearest-colour stand-in replaces the network, so no TensorFlow, dataset or Kaggle account is needed.

## Output

```text
Loaded 20 training images, resized to 32 x 32
Submission file saved to submission.csv

  id   drawn        written to submission.csv
  109  dog          dog
  120  ship         ship
  108  airplane     airplane
  105  ship         ship
  103  ship         ship

Rows with the right id and class: 20 of 20
OK: every submission row matches its image
```

## Run it yourself

```bash
git clone https://github.com/ataturhan21/Cifar10-Image-Classification.git
cd Cifar10-Image-Classification
./start.sh
```

It needs [uv](https://docs.astral.sh/uv/getting-started/installation/).

[What is proven, and what is not](what-is-proven.md) · [Source code](https://github.com/ataturhan21/Cifar10-Image-Classification) · [Notebook](https://github.com/ataturhan21/Cifar10-Image-Classification/blob/main/cifar10-image-classification.ipynb)
