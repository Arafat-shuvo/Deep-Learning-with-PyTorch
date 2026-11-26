
# Python Array Operations with NumPy

A practical guide to Python array operations using **NumPy**, covering array creation, indexing, slicing, mathematical operations, reshaping, broadcasting, and matrix operations.

## 📚 Learning Objectives

- Understand NumPy arrays and their properties.
- Create and initialize arrays.
- Perform indexing and slicing.
- Apply mathematical and statistical operations.
- Understand array reshaping and broadcasting.
- Perform matrix and linear algebra operations.
- Prepare numerical data for Machine Learning and Deep Learning.

## 1. Import NumPy

```python
import numpy as np
```

## 2. Array Creation

```python
# 1D Array
arr = np.array([1, 2, 3, 4, 5])

# 2D Array
matrix = np.array([
    [1, 2, 3],
    [4, 5, 6]
])

# Zeros
np.zeros((2, 3))

# Ones
np.ones((2, 3))

# Range
np.arange(0, 10, 2)

# Random Array
np.random.rand(3, 3)
```

## 3. Array Attributes

```python
arr = np.array([[1, 2, 3], [4, 5, 6]])

print(arr.ndim)    # Dimensions
print(arr.shape)   # Shape
print(arr.size)    # Total elements
print(arr.dtype)   # Data type
```

## 4. Indexing and Slicing

```python
arr = np.array([10, 20, 30, 40, 50])

print(arr[0])      # 10
print(arr[-1])     # 50
print(arr[1:4])    # [20 30 40]
print(arr[:3])     # [10 20 30]
```

2D Array indexing:

```python
matrix = np.array([
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9]
])

print(matrix[0, 1])  # 2
print(matrix[1, :])  # Second row
print(matrix[:, 0])  # First column
```

## 5. Mathematical Operations

```python
a = np.array([10, 20, 30])
b = np.array([1, 2, 3])

print(a + b)
print(a - b)
print(a * b)
print(a / b)
print(a ** 2)
```

## 6. Aggregate Operations

```python
arr = np.array([10, 20, 30, 40, 50])

print(np.sum(arr))
print(np.mean(arr))
print(np.median(arr))
print(np.min(arr))
print(np.max(arr))
print(np.std(arr))
print(np.var(arr))
```

## 7. Reshaping Arrays

```python
arr = np.arange(1, 13)

matrix = arr.reshape(3, 4)

print(matrix)

# Flatten
print(matrix.flatten())

# Transpose
print(matrix.T)
```

## 8. Broadcasting

Broadcasting allows NumPy to perform operations on arrays with compatible shapes.

```python
a = np.array([1, 2, 3])

print(a + 10)

matrix = np.array([
    [1, 2, 3],
    [4, 5, 6]
])

print(matrix + a)
```

## 9. Matrix Operations

```python
A = np.array([
    [1, 2],
    [3, 4]
])

B = np.array([
    [5, 6],
    [7, 8]
])

# Matrix Addition
print(A + B)

# Matrix Multiplication
print(np.dot(A, B))

# Matrix Transpose
print(A.T)

# Determinant
print(np.linalg.det(A))

# Inverse
print(np.linalg.inv(A))
```

## 10. Boolean Indexing and Filtering

```python
arr = np.array([10, 25, 30, 45, 50])

print(arr[arr > 30])

print(arr[arr % 2 == 0])
```

## 11. Useful NumPy Functions

| Function | Description |
|---|---|
| `np.array()` | Create an array |
| `np.zeros()` | Create zero-filled array |
| `np.ones()` | Create one-filled array |
| `np.arange()` | Generate sequences |
| `np.reshape()` | Change array shape |
| `np.concatenate()` | Join arrays |
| `np.split()` | Split arrays |
| `np.sort()` | Sort elements |
| `np.unique()` | Find unique values |
| `np.where()` | Conditional selection |
| `np.argmax()` | Index of maximum |
| `np.argmin()` | Index of minimum |

## 12. Practical Applications in AI

NumPy array operations are fundamental to:

- Image processing and pixel manipulation.
- Feature extraction and preprocessing.
- Machine Learning datasets.
- Neural network computations.
- Matrix multiplication in Deep Learning.
- Medical image analysis.
- Numerical optimization.

## 🎯 Practice Tasks

- [ ] Create 1D, 2D, and 3D arrays.
- [ ] Perform indexing and slicing.
- [ ] Implement arithmetic operations.
- [ ] Calculate mean, median, and standard deviation.
- [ ] Reshape and transpose arrays.
- [ ] Practice broadcasting.
- [ ] Implement matrix multiplication.
- [ ] Filter arrays using Boolean indexing.
- [ ] Solve 10 NumPy programming problems.

## 🛠️ Requirements

```bash
pip install numpy
```

## 📖 References

- [NumPy Official Documentation](https://numpy.org/doc/)
- [NumPy Quickstart Tutorial](https://numpy.org/doc/stable/user/quickstart.html)
- [NumPy API Reference](https://numpy.org/doc/stable/reference/)
