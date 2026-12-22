# What is proven

Each claim this project makes, with its proof. The tests are in [`tests/`](https://github.com/ataturhan21/Cifar10-Image-Classification/tree/main/tests), and [GitHub Actions](https://github.com/ataturhan21/Cifar10-Image-Classification/actions/workflows/checks.yml) runs them on Ubuntu and Windows. "Start run" is `./start.sh`, whose output is on the [demo page](index.md).

| Claim | Proof | State |
| --- | --- | --- |
| A fresh clone runs with 1 command | Start run; the `start` job in GitHub Actions repeats it | proven |
| Every submission row matches its image | Start run: 20 of 20 rows right. `test_submission.py`: `test_submission_ids_remain_aligned_with_predictions` | proven |
| Training and prediction use the same class order | `test_submission.py`: `test_training_label_order_does_not_change_class_encoding` | proven |
| A missing or unreadable image stops the run | `test_submission.py`: `test_unreadable_image_fails_instead_of_silently_dropping_a_row` | proven |
| An unknown label stops the run | `test_submission.py`: `test_unknown_training_class_is_rejected` | proven |
| The last, smaller batch is used in training | `test_training_batches.py`: `test_partial_batch_is_included`, `test_dataset_smaller_than_batch_size_gets_a_training_step` | proven |

## Not proven yet

| Claim | What is missing | State |
| --- | --- | --- |
| How accurate the network is on real photos | A training run of the current code. The outputs saved in the notebook (0.5529 validation accuracy after 5 epochs) come from an older version, so the README no longer lists them | not proven |
| The full notebook runs from start to end | The start command skips TensorFlow, the training step and the Kaggle files. Library versions for a full run are not pinned | not proven |
| Augmentation, dropout and L2 improve the result | No comparison run is recorded | not proven |
| A Kaggle leaderboard score | No submission of the current code is recorded | not proven |
