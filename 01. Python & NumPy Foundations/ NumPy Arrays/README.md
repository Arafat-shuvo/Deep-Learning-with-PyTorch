# NumPy Arrays — Beginner-Friendly Practice

This folder contains a hands-on Python script to understand NumPy arrays from the basics to commonly used operations in data science and deep learning.

## Files

- `numpy_arrays.py` — 20 commented examples covering NumPy array fundamentals.

## 1. Installation

Install NumPy if it is not already installed:

```bash
python -m pip install numpy
```

## 2. Run the script

Open a terminal in this folder and run:

```bash
python numpy_arrays.py
```

The script prints each concept and its output in the terminal.

## 3. Topics covered

| No. | Topic | What you will learn |
|---:|---|---|
| 1 | Creating arrays | Convert Python lists into NumPy arrays |
| 2 | Dimensions | Understand 0D, 1D, 2D and 3D arrays |
| 3 | Array attributes | `shape`, `ndim`, `size`, `dtype`, `nbytes` |
| 4 | Array creation functions | `zeros`, `ones`, `full`, `eye`, `arange`, `linspace` |
| 5 | Data types | Integer, float and `astype()` |
| 6 | Indexing | Access individual elements, rows and columns |
| 7 | Slicing | Select ranges and sub-arrays |
| 8 | Modifying arrays | Update values and understand copying |
| 9 | Reshape and flatten | Change array shape without changing its data |
| 10 | Arithmetic | Element-wise calculations and scalar operations |
| 11 | Statistics | Sum, mean, median, standard deviation and variance |
| 12 | Axis | Perform calculations row-wise and column-wise |
| 13 | Boolean filtering | Select values using conditions and masks |
| 14 | Sorting and unique | Sort values and count unique elements |
| 15 | Concatenation and splitting | Join and split arrays |
| 16 | Broadcasting | Perform operations between compatible shapes |
| 17 | Random arrays | Generate random values with a reproducible seed |
| 18 | Linear algebra | Matrix multiplication, transpose, determinant and inverse |
| 19 | NaN handling | Detect and ignore missing numerical values |
| 20 | Mini ML example | Separate feature matrix `X` and target vector `y` |

## 4. Important concepts to remember

### Array dimensions

- **0D:** A single scalar value.
- **1D:** A vector, such as `[10, 20, 30]`.
- **2D:** A matrix containing rows and columns.
- **3D:** A collection or stack of matrices.

### Shape

For a 2D array, `shape` returns:

```python
array.shape  # (number_of_rows, number_of_columns)
```

### Axis

For a 2D array:

- `axis=0`: operate vertically, down the rows, producing a result for each column.
- `axis=1`: operate horizontally, across the columns, producing a result for each row.

### Broadcasting

Broadcasting allows NumPy to perform operations on arrays with compatible shapes without manually repeating values.

### Features and target

In a typical machine-learning dataset:

- `X` contains input features.
- `y` contains the target/output values.
- `X.shape[0]` gives the number of samples.
- `X.shape[1]` gives the number of features.

## 5. Recommended practice

1. Run the complete script once.
2. Change the sample values and run it again.
3. Predict the output before executing each section.
4. Experiment with different array shapes.
5. Practise `reshape`, indexing, slicing, broadcasting and `axis` carefully.

**Learning goal:** Become comfortable with NumPy arrays before moving to Pandas, machine learning, and PyTorch tensors.
