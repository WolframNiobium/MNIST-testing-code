# MNIST Classification Using Experimentally Calibrated Four-Bit Responses

This repository documents a Python workflow for classifying handwritten digits using an experimental four-bit response lookup table. MNIST images are cropped, binarized, and divided into groups of four consecutive pixels. Each group is mapped to a response sampled from a Gaussian distribution parameterized by the experimental measurements. A single trainable softmax layer performs digit classification.

The script implements a software classification workflow using experimental response parameters. The experimental response table is fixed during classifier training.

The script imports the following packages:

- NumPy
- pandas
- Matplotlib
- Keras
- scikit-learn

Keras also requires a configured backend. TensorFlow can be used for this purpose. An example installation command is:

```bash
python -m pip install tensorflow keras numpy pandas matplotlib scikit-learn
```

## Input data format

### MNIST dataset

The local `mnist.npz` archive must contain these arrays:

| Key | Content |
| --- | --- |
| `x_train` | Training images with shape `(N_train, 28, 28)`. |
| `y_train` | Corresponding integer digit labels, 0–9. |
| `x_test` | Test images with shape `(N_test, 28, 28)`. |
| `y_test` | Corresponding integer digit labels, 0–9. |

The script expects grayscale pixel values on the original 0–255 scale. It loads this archive locally and does not download MNIST automatically.

### Experimental response CSV

The current CSV reader is specific to the original experimental export layout:

1. The first column is ignored.
2. The fifth data row (`dff.iloc[4]`, excluding the header) supplies the numerical values.
3. Each remaining column name must contain a four-bit pattern at Python slice `[11:15]`, corresponding to characters 12–15.
4. All patterns from `0000` to `1111` require both a response mean and a non-negative response standard deviation.

**The reader identifies the largest value within each pattern as the mean and a remaining value as the standard deviation; it does not distinguish them by their column labels.** If more than two values occur for a pattern, only the last remaining error value is retained. Verify this layout and the printed `Data` and `Error` dictionaries before using the outputs. Standard errors or confidence-interval widths must not be used directly as standard deviations.

For each four-bit pattern, the mapping samples a response as:

```python
response = np.random.normal(response_mean, response_standard_deviation)
```

Responses are sampled once during preprocessing and then remain fixed throughout training. No clipping or additional normalization is applied to the sampled responses.

## Running the script

From the directory containing the script and `mnist.npz`, run:

```bash
python MNIST_mode_code.py response.csv
```

Replace `response.csv` with the actual experimental CSV filename or path. The script displays preprocessing figures; depending on the plotting backend, close each figure window to allow execution to continue.

## Processing and model settings

| Setting | Current implementation |
| --- | --- |
| Original image size | 28 × 28 pixels. |
| Cropped image size | 24 × 20 pixels, based on the nonzero-pixel bounding box. |
| Binarization | Pixel values greater than 128 become 1; all others become 0. |
| Pixel grouping | Row-major flattening, followed by consecutive groups of four pixels. |
| Response features | 120 per image: `(24 × 20) / 4`. |
| Training subset | First up to 40,000 retained images from the original training split. |
| Validation and test subsets | First up to 8,000 retained images from the original test split, divided equally using `random_state=42`. |
| Classifier | One dense layer with 10 softmax outputs. |
| Loss | Categorical cross-entropy. |
| Optimizer | Adam, using the installed Keras defaults. |
| Training | 20 epochs, batch size 200. |
| Random seed | `set_random_seed(1234)`. |

The reported accuracy is calculated on the final test subset, containing up to 4,000 images. The other half is used for validation during training. The split is not stratified, and the script does not select the best epoch or use early stopping: evaluation uses the model after epoch 20.

This is an evaluation on retained, cropped MNIST images, rather than the full original 10,000-image MNIST test set. Record the actual retained sample counts when reporting results. Each invocation produces one random-seed realization; it does not estimate accuracy variation across repeated runs.

## Outputs

| Output | Description |
| --- | --- |
| `<input_stem>_training_epoch_history.csv` | Training and validation loss and accuracy for each epoch. |
| `<input_stem>_accuracy_<value>%_confusion_matrix.csv` | Final-test confusion matrix; rows represent true classes and columns represent predicted classes. |
| `mnist_trim_comparison.png` | Original and cropped image visualization. |
| `trimmed_mnist_grid.png` | Grid of nine retained images. |
| `mnist_binary_comparison.png` | Binarization visualization. |

The console prints the response dictionaries, subset sizes, timing information, final test accuracy, and confusion matrix. CSV outputs use the input CSV path as their prefix; figures are saved in the current working directory. Re-running with the same inputs can overwrite output files. Model weights are not saved by the current script.


## License and citation

The authors should add the chosen code license, manuscript citation, and archived software DOI before the public publication release. These details are not specified in the supplied script.
