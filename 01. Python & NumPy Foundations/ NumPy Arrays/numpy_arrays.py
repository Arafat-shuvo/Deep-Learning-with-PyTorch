"""
NUMPY ARRAYS — BEGINNER FRIENDLY PRACTICE
========================================
Run:
    python numpy_arrays.py

Install NumPy if needed:
    python -m pip install numpy

This script demonstrates the most useful NumPy array concepts step by step.
"""

import numpy as np


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# 1. Importing NumPy and creating arrays
section("1. CREATING NUMPY ARRAYS")

python_list = [10, 20, 30, 40]
arr = np.array(python_list)

print("Python list:", python_list)
print("NumPy array:", arr)
print("Type:", type(arr))


# 2. 0D, 1D, 2D and 3D arrays
section("2. ARRAY DIMENSIONS")

scalar = np.array(25)  # 0D: a single value
vector = np.array([10, 20, 30])  # 1D: a row of values
matrix = np.array([[1, 2, 3], [4, 5, 6]])  # 2D: rows and columns
cube = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])  # 3D

for name, value in [
    ("Scalar", scalar),
    ("Vector", vector),
    ("Matrix", matrix),
    ("3D array", cube),
]:
    print(f"{name}:\n{value}")
    print("ndim:", value.ndim)


# 3. Important array attributes
section("3. ARRAY ATTRIBUTES")

data = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32)
print("Array:\n", data)
print("Shape (rows, columns):", data.shape)
print("Number of dimensions:", data.ndim)
print("Total number of elements:", data.size)
print("Data type:", data.dtype)
print("Bytes used by elements:", data.nbytes)


# 4. Creating arrays with NumPy functions
section("4. ARRAY CREATION FUNCTIONS")

print("Zeros:\n", np.zeros((2, 3)))
print("Ones:\n", np.ones((2, 3)))
print("Full of sevens:\n", np.full((2, 2), 7))
print("Identity matrix:\n", np.eye(3))
print("Range 0 to 9:", np.arange(10))
print("Even numbers:", np.arange(0, 11, 2))
print("Five equally spaced values:", np.linspace(0, 1, 5))


# 5. Data types
section("5. DATA TYPES (DTYPE)")

integers = np.array([1, 2, 3], dtype=np.int64)
decimals = np.array([1, 2, 3], dtype=np.float32)
print("Integer array:", integers, integers.dtype)
print("Float array:", decimals, decimals.dtype)
print("Converted to float:", integers.astype(float))


# 6. Indexing
section("6. INDEXING")

numbers = np.array([10, 20, 30, 40, 50])
print("Array:", numbers)
print("First element:", numbers[0])
print("Third element:", numbers[2])
print("Last element:", numbers[-1])

table = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]])
print("Matrix:\n", table)
print("First row:", table[0])
print("Second row, third column:", table[1, 2])
print("Last row, first column:", table[-1, 0])


# 7. Slicing
section("7. SLICING")

values = np.array([0, 10, 20, 30, 40, 50])
print("Original:", values)
print("Index 1 to 3:", values[1:4])
print("From beginning to index 2:", values[:3])
print("From index 3 onward:", values[3:])
print("Every second element:", values[::2])
print("Reversed:", values[::-1])

print("First two rows and last two columns:\n", table[:2, 1:])


# 8. Changing array values
section("8. MODIFYING ARRAYS")

modified = np.array([1, 2, 3, 4, 5])
modified[0] = 100
modified[1:3] = [200, 300]
print("After modification:", modified)

matrix_copy = table.copy()
matrix_copy[0, 0] = 999
print("Original matrix first value:", table[0, 0])
print("Copied matrix first value:", matrix_copy[0, 0])


# 9. Reshape and flatten
section("9. RESHAPE AND FLATTEN")

one_to_twelve = np.arange(1, 13)
reshaped = one_to_twelve.reshape(3, 4)
print("1D array:", one_to_twelve)
print("Reshaped to 3x4:\n", reshaped)
print("Flattened:", reshaped.flatten())
print("Reshaped with inferred dimension:\n", one_to_twelve.reshape(2, -1))


# 10. Arithmetic operations (element-wise)
section("10. ARRAY ARITHMETIC")

a = np.array([10, 20, 30])
b = np.array([1, 2, 3])
print("a + b:", a + b)
print("a - b:", a - b)
print("a * b:", a * b)
print("a / b:", a / b)
print("a ** 2:", a ** 2)
print("a + 5:", a + 5)  # scalar broadcasting


# 11. Aggregation and statistics
section("11. AGGREGATION AND STATISTICS")

scores = np.array([60, 70, 80, 90, 100])
print("Sum:", np.sum(scores))
print("Mean:", np.mean(scores))
print("Median:", np.median(scores))
print("Minimum:", np.min(scores))
print("Maximum:", np.max(scores))
print("Standard deviation:", np.std(scores))
print("Variance:", np.var(scores))
print("Index of maximum:", np.argmax(scores))
print("Index of minimum:", np.argmin(scores))


# 12. Axis: operations by rows and columns
section("12. UNDERSTANDING AXIS")

marks = np.array([[80, 70, 90], [60, 85, 75], [95, 90, 100]])
print("Marks (rows=students, columns=subjects):\n", marks)
print("Sum of each column (axis=0):", np.sum(marks, axis=0))
print("Sum of each row (axis=1):", np.sum(marks, axis=1))
print("Column means:", np.mean(marks, axis=0))
print("Row means:", np.mean(marks, axis=1))


# 13. Boolean filtering
section("13. BOOLEAN MASKING / FILTERING")

temperatures = np.array([18, 22, 25, 29, 31, 16])
mask = temperatures > 25
print("Temperatures:", temperatures)
print("Condition (temperature > 25):", mask)
print("Filtered values:", temperatures[mask])
print("Values between 20 and 30:", temperatures[
    (temperatures >= 20) & (temperatures <= 30)
])


# 14. Sorting and unique values
section("14. SORTING AND UNIQUE VALUES")

messy = np.array([4, 2, 4, 1, 3, 2, 5])
print("Original:", messy)
print("Sorted:", np.sort(messy))
print("Unique values:", np.unique(messy))
unique_values, counts = np.unique(messy, return_counts=True)
print("Unique values:", unique_values)
print("Frequency:", counts)


# 15. Joining and splitting arrays
section("15. CONCATENATION AND SPLITTING")

left = np.array([1, 2, 3])
right = np.array([4, 5, 6])
print("Concatenated:", np.concatenate((left, right)))

top = np.array([[1, 2], [3, 4]])
bottom = np.array([[5, 6], [7, 8]])
print("Vertical stack:\n", np.vstack((top, bottom)))
print("Horizontal stack:\n", np.hstack((top, bottom)))
print("Split:", np.split(np.arange(8), 4))


# 16. Broadcasting
section("16. BROADCASTING")

matrix = np.array([[1, 2, 3], [4, 5, 6]])
row = np.array([10, 20, 30])
print("Matrix:\n", matrix)
print("Row:", row)
print("Matrix + row (broadcasting):\n", matrix + row)
print("Matrix multiplied by 2:\n", matrix * 2)


# 17. Random numbers and reproducibility
section("17. RANDOM ARRAYS")

rng = np.random.default_rng(seed=42)
print("Random floats:", rng.random(4))
print("Random integers:", rng.integers(1, 10, size=5))
print("Random 2x3 matrix:\n", rng.random((2, 3)))
print("Normal distribution:", rng.normal(loc=0, scale=1, size=5))


# 18. Matrix operations
section("18. BASIC LINEAR ALGEBRA")

m1 = np.array([[1, 2], [3, 4]])
m2 = np.array([[5, 6], [7, 8]])
print("Element-wise multiplication:\n", m1 * m2)
print("Matrix multiplication (@):\n", m1 @ m2)
print("Transpose:\n", m1.T)
print("Determinant:", np.linalg.det(m1))
print("Inverse:\n", np.linalg.inv(m1))


# 19. Handling missing / invalid values
section("19. NaN VALUES")

measurements = np.array([10.0, 12.0, np.nan, 15.0])
print("Measurements:", measurements)
print("NaN mask:", np.isnan(measurements))
print("Mean ignoring NaN:", np.nanmean(measurements))
cleaned = measurements[~np.isnan(measurements)]
print("After removing NaN:", cleaned)


# 20. A tiny machine-learning style example
section("20. MINI ML EXAMPLE: FEATURES AND TARGET")

# Each row is one student; columns are study hours and attendance percentage.
X = np.array([
    [2.0, 60.0],
    [4.0, 75.0],
    [6.0, 80.0],
    [8.0, 95.0],
])
y = np.array([45, 60, 75, 90])

print("Feature matrix X:\n", X)
print("Target vector y:", y)
print("Number of samples:", X.shape[0])
print("Number of features:", X.shape[1])
print("Study hours column:", X[:, 0])
print("Attendance column:", X[:, 1])
print("Average of each feature:", X.mean(axis=0))

print("\nAll NumPy array examples completed successfully!")
