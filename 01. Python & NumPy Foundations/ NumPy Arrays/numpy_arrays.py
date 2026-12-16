"""
NUMPY ARRAYS — BEGINNER FRIENDLY PRACTICE
========================================
Run:
    python numpy_arrays.py

Install NumPy if needed:
    python -m pip install numpy

This script demonstrates the most useful NumPy array concepts step by step.
"""
# বাংলা ব্যাখ্যা:
#   এই ফাইলে NumPy array-এর সবচেয়ে দরকারি ধারণাগুলো ধাপে ধাপে ২০টি সেকশনে দেখানো হয়েছে।
#   Deep Learning-এ PyTorch tensor ব্যবহারের আগে NumPy array ভালো করে বোঝা জরুরি,
#   কারণ দুটোর নিয়মকানুন প্রায় একই।
#   চালানোর নিয়ম: python numpy_arrays.py

# NumPy ইমপোর্ট করছি, সংক্ষেপে np নামে ব্যবহার করব
import numpy as np


# প্রতিটা সেকশনের আগে সুন্দর করে শিরোনাম প্রিন্ট করার ছোট helper ফাংশন
def section(title):
    print("\n" + "=" * 70)   # ৭০টা '=' দিয়ে উপরের লাইন
    print(title)             # সেকশনের নাম
    print("=" * 70)          # নিচের লাইন


# 1. Importing NumPy and creating arrays
# বাংলা: Python list থেকে NumPy array বানানো
section("1. CREATING NUMPY ARRAYS")

python_list = [10, 20, 30, 40]    # সাধারণ Python list
arr = np.array(python_list)       # list কে NumPy array-তে রূপান্তর

print("Python list:", python_list)
print("NumPy array:", arr)
print("Type:", type(arr))         # numpy.ndarray দেখাবে (n-dimensional array)


# 2. 0D, 1D, 2D and 3D arrays
# বাংলা: Array-এর dimension (মাত্রা) = কয়টা [ ] এর স্তর আছে
section("2. ARRAY DIMENSIONS")

scalar = np.array(25)  # 0D: a single value
                       # ০ মাত্রা: শুধু একটা সংখ্যা
vector = np.array([10, 20, 30])  # 1D: a row of values
                                 # ১ মাত্রা: এক সারি মান
matrix = np.array([[1, 2, 3], [4, 5, 6]])  # 2D: rows and columns
                                           # ২ মাত্রা: সারি (row) ও কলাম (column)
cube = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])  # 3D
                                                       # ৩ মাত্রা: matrix-এর স্তূপ

# চারটা array এক loop-এ প্রিন্ট করছি; ndim দিয়ে মাত্রা সংখ্যা দেখাচ্ছি
for name, value in [
    ("Scalar", scalar),
    ("Vector", vector),
    ("Matrix", matrix),
    ("3D array", cube),
]:
    print(f"{name}:\n{value}")
    print("ndim:", value.ndim)


# 3. Important array attributes
# বাংলা: Array-এর গুরুত্বপূর্ণ বৈশিষ্ট্য (attribute)
section("3. ARRAY ATTRIBUTES")

data = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32)   # dtype দিয়ে ডেটার ধরন (32-bit integer) ঠিক করে দিলাম
print("Array:\n", data)
print("Shape (rows, columns):", data.shape)        # আকৃতি: (2, 3) মানে ২ row, ৩ column
print("Number of dimensions:", data.ndim)          # মাত্রা সংখ্যা: 2
print("Total number of elements:", data.size)      # মোট element: 6
print("Data type:", data.dtype)                    # ডেটার ধরন: int32
print("Bytes used by elements:", data.nbytes)      # মেমোরি: ৬ × ৪ = ২৪ বাইট


# 4. Creating arrays with NumPy functions
# বাংলা: হাতে লেখার বদলে NumPy ফাংশন দিয়ে দ্রুত array বানানো
section("4. ARRAY CREATION FUNCTIONS")

print("Zeros:\n", np.zeros((2, 3)))                       # সব 0 দিয়ে ভরা (2x3)
print("Ones:\n", np.ones((2, 3)))                         # সব 1 দিয়ে ভরা (2x3)
print("Full of sevens:\n", np.full((2, 2), 7))            # সব 7 দিয়ে ভরা (2x2)
print("Identity matrix:\n", np.eye(3))                    # identity matrix: কর্ণে 1, বাকি 0
print("Range 0 to 9:", np.arange(10))                     # 0 থেকে 9 (শেষ সংখ্যা ধরা হয় না)
print("Even numbers:", np.arange(0, 11, 2))               # 0 থেকে 10, ২ করে লাফে
print("Five equally spaced values:", np.linspace(0, 1, 5))  # 0 ও 1-এর মধ্যে সমান দূরত্বে ৫টা মান


# 5. Data types
# বাংলা: dtype = array-এর ভেতরের সংখ্যার ধরন; এটা মেমোরি ও নির্ভুলতা ঠিক করে
section("5. DATA TYPES (DTYPE)")

integers = np.array([1, 2, 3], dtype=np.int64)       # 64-bit পূর্ণসংখ্যা
decimals = np.array([1, 2, 3], dtype=np.float32)     # 32-bit দশমিক সংখ্যা (deep learning-এ এটাই সাধারণ)
print("Integer array:", integers, integers.dtype)
print("Float array:", decimals, decimals.dtype)
print("Converted to float:", integers.astype(float))  # astype দিয়ে dtype বদলানো (নতুন array তৈরি হয়)


# 6. Indexing
# বাংলা: Index দিয়ে নির্দিষ্ট element তোলা; index গোনা শুরু হয় 0 থেকে
section("6. INDEXING")

numbers = np.array([10, 20, 30, 40, 50])
print("Array:", numbers)
print("First element:", numbers[0])        # প্রথম element
print("Third element:", numbers[2])        # তৃতীয় element (index 2)
print("Last element:", numbers[-1])        # নেগেটিভ index শেষ থেকে গোনে: -1 = সবশেষ

table = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]])
print("Matrix:\n", table)
print("First row:", table[0])                      # প্রথম row পুরোটা
print("Second row, third column:", table[1, 2])    # [row, column] = 60
print("Last row, first column:", table[-1, 0])     # শেষ row-এর প্রথম column = 70


# 7. Slicing
# বাংলা: Slicing = [শুরু:শেষ:ধাপ]; শেষ index বাদ যায়
section("7. SLICING")

values = np.array([0, 10, 20, 30, 40, 50])
print("Original:", values)
print("Index 1 to 3:", values[1:4])                 # index 1,2,3 → [10, 20, 30]
print("From beginning to index 2:", values[:3])     # শুরু থেকে index 2 পর্যন্ত → [0, 10, 20]
print("From index 3 onward:", values[3:])           # index 3 থেকে শেষ পর্যন্ত → [30, 40, 50]
print("Every second element:", values[::2])         # একটা পরপর → [0, 20, 40]
print("Reversed:", values[::-1])                    # উল্টো করে

print("First two rows and last two columns:\n", table[:2, 1:])   # প্রথম ২ row এবং শেষ ২ column


# 8. Changing array values
# বাংলা: Array-এর মান পরিবর্তন করা এবং copy-র গুরুত্ব
section("8. MODIFYING ARRAYS")

modified = np.array([1, 2, 3, 4, 5])
modified[0] = 100                    # একটা মান বদলানো
modified[1:3] = [200, 300]           # একসাথে দুটো মান বদলানো
print("After modification:", modified)

matrix_copy = table.copy()           # .copy() আলাদা কপি বানায়, মূল array অক্ষত থাকে
matrix_copy[0, 0] = 999
print("Original matrix first value:", table[0, 0])        # এখনও 10
print("Copied matrix first value:", matrix_copy[0, 0])    # 999


# 9. Reshape and flatten
# বাংলা: ডেটা একই থাকে, শুধু আকৃতি বদলায়
section("9. RESHAPE AND FLATTEN")

one_to_twelve = np.arange(1, 13)               # 1 থেকে 12
reshaped = one_to_twelve.reshape(3, 4)         # 3 row × 4 column (মোট element মিলতে হবে: 12 = 3×4)
print("1D array:", one_to_twelve)
print("Reshaped to 3x4:\n", reshaped)
print("Flattened:", reshaped.flatten())        # আবার 1-D বানানো
print("Reshaped with inferred dimension:\n", one_to_twelve.reshape(2, -1))   # -1 = NumPy নিজে হিসাব করবে (এখানে 6)


# 10. Arithmetic operations (element-wise)
# বাংলা: সব অপারেশন element-wise, অর্থাৎ একই অবস্থানের মানের সাথে মানের
section("10. ARRAY ARITHMETIC")

a = np.array([10, 20, 30])
b = np.array([1, 2, 3])
print("a + b:", a + b)       # [11, 22, 33]
print("a - b:", a - b)       # [9, 18, 27]
print("a * b:", a * b)       # [10, 40, 90]
print("a / b:", a / b)       # [10, 10, 10]
print("a ** 2:", a ** 2)     # প্রতিটার বর্গ
print("a + 5:", a + 5)  # scalar broadcasting
                        # একটা সংখ্যা সবার সাথে যোগ হয়


# 11. Aggregation and statistics
# বাংলা: অনেক মান থেকে একটা সারাংশ-মান বের করা
section("11. AGGREGATION AND STATISTICS")

scores = np.array([60, 70, 80, 90, 100])
print("Sum:", np.sum(scores))                   # যোগফল = 400
print("Mean:", np.mean(scores))                 # গড় = 80
print("Median:", np.median(scores))             # মধ্যমা (সাজালে মাঝের মান) = 80
print("Minimum:", np.min(scores))               # সর্বনিম্ন
print("Maximum:", np.max(scores))               # সর্বোচ্চ
print("Standard deviation:", np.std(scores))    # গড় থেকে মানগুলো কতটা ছড়ানো
print("Variance:", np.var(scores))              # variance = std এর বর্গ
print("Index of maximum:", np.argmax(scores))   # সর্বোচ্চ মানটা কোন index-এ
print("Index of minimum:", np.argmin(scores))   # সর্বনিম্ন মানটা কোন index-এ


# 12. Axis: operations by rows and columns
# বাংলা: axis=0 মানে উপর থেকে নিচে (column ধরে), axis=1 মানে বাম থেকে ডানে (row ধরে)
section("12. UNDERSTANDING AXIS")

marks = np.array([[80, 70, 90], [60, 85, 75], [95, 90, 100]])
print("Marks (rows=students, columns=subjects):\n", marks)   # row = ছাত্র, column = বিষয়
print("Sum of each column (axis=0):", np.sum(marks, axis=0))   # প্রতিটা বিষয়ের মোট নম্বর
print("Sum of each row (axis=1):", np.sum(marks, axis=1))      # প্রতিটা ছাত্রের মোট নম্বর
print("Column means:", np.mean(marks, axis=0))                 # প্রতিটা বিষয়ের গড়
print("Row means:", np.mean(marks, axis=1))                    # প্রতিটা ছাত্রের গড়


# 13. Boolean filtering
# বাংলা: শর্ত দিয়ে ডেটা ছাঁটাই; শর্তের ফল True/False-এর array (mask)
section("13. BOOLEAN MASKING / FILTERING")

temperatures = np.array([18, 22, 25, 29, 31, 16])
mask = temperatures > 25            # কোন কোন তাপমাত্রা ২৫ এর বেশি
print("Temperatures:", temperatures)
print("Condition (temperature > 25):", mask)
print("Filtered values:", temperatures[mask])    # শুধু True জায়গার মান: [29, 31]
print("Values between 20 and 30:", temperatures[
    (temperatures >= 20) & (temperatures <= 30)
])
# একাধিক শর্ত জুড়তে & (এবং) ব্যবহার করতে হয়, প্রতিটা শর্ত ব্রাকেটে রাখতে হয়


# 14. Sorting and unique values
# বাংলা: সাজানো এবং ডুপ্লিকেট বাদ দিয়ে ইউনিক মান বের করা
section("14. SORTING AND UNIQUE VALUES")

messy = np.array([4, 2, 4, 1, 3, 2, 5])
print("Original:", messy)
print("Sorted:", np.sort(messy))                 # ছোট থেকে বড়
print("Unique values:", np.unique(messy))        # ডুপ্লিকেট ছাড়া মান
unique_values, counts = np.unique(messy, return_counts=True)   # প্রতিটা ইউনিক মান কতবার এসেছে
print("Unique values:", unique_values)
print("Frequency:", counts)                      # frequency = পুনরাবৃত্তির সংখ্যা


# 15. Joining and splitting arrays
# বাংলা: Array জোড়া লাগানো এবং ভাগ করা
section("15. CONCATENATION AND SPLITTING")

left = np.array([1, 2, 3])
right = np.array([4, 5, 6])
print("Concatenated:", np.concatenate((left, right)))     # একটার পর একটা জুড়ে: [1,2,3,4,5,6]

top = np.array([[1, 2], [3, 4]])
bottom = np.array([[5, 6], [7, 8]])
print("Vertical stack:\n", np.vstack((top, bottom)))       # উপরে-নিচে জোড়া (4x2)
print("Horizontal stack:\n", np.hstack((top, bottom)))     # পাশাপাশি জোড়া (2x4)
print("Split:", np.split(np.arange(8), 4))                 # ৮টা সংখ্যাকে ৪ ভাগে ভাগ


# 16. Broadcasting
# বাংলা: ছোট shape-এর array বড় shape-এর সাথে মিলিয়ে অপারেশন
section("16. BROADCASTING")

matrix = np.array([[1, 2, 3], [4, 5, 6]])
row = np.array([10, 20, 30])
print("Matrix:\n", matrix)
print("Row:", row)
print("Matrix + row (broadcasting):\n", matrix + row)     # row প্রতিটা সারিতে যোগ হয়
print("Matrix multiplied by 2:\n", matrix * 2)            # 2 প্রতিটা element-এর সাথে গুণ হয়


# 17. Random numbers and reproducibility
# বাংলা: seed ঠিক করলে প্রতিবার একই random সংখ্যা পাওয়া যায় (reproducibility)
section("17. RANDOM ARRAYS")

rng = np.random.default_rng(seed=42)                      # random generator, seed=42
print("Random floats:", rng.random(4))                    # 0 থেকে 1-এর মধ্যে ৪টা দশমিক সংখ্যা
print("Random integers:", rng.integers(1, 10, size=5))    # 1 থেকে 9-এর মধ্যে ৫টা পূর্ণসংখ্যা
print("Random 2x3 matrix:\n", rng.random((2, 3)))         # random 2x3 matrix
print("Normal distribution:", rng.normal(loc=0, scale=1, size=5))   # গড় 0, std 1 এমন normal distribution থেকে নমুনা


# 18. Matrix operations
# বাংলা: মৌলিক linear algebra, যা neural network-এর ভিত্তি
section("18. BASIC LINEAR ALGEBRA")

m1 = np.array([[1, 2], [3, 4]])
m2 = np.array([[5, 6], [7, 8]])
print("Element-wise multiplication:\n", m1 * m2)      # element-wise গুণ
print("Matrix multiplication (@):\n", m1 @ m2)        # আসল matrix গুণ
print("Transpose:\n", m1.T)                           # transpose: row ↔ column
print("Determinant:", np.linalg.det(m1))              # determinant = 1*4 - 2*3 = -2
print("Inverse:\n", np.linalg.inv(m1))                # inverse matrix


# 19. Handling missing / invalid values
# বাংলা: NaN = Not a Number, অর্থাৎ হারিয়ে যাওয়া বা অবৈধ মান
section("19. NaN VALUES")

measurements = np.array([10.0, 12.0, np.nan, 15.0])
print("Measurements:", measurements)
print("NaN mask:", np.isnan(measurements))                    # কোনটা NaN তা True/False দিয়ে দেখায়
print("Mean ignoring NaN:", np.nanmean(measurements))         # NaN বাদ দিয়ে গড় (সাধারণ mean দিলে ফল NaN আসত)
cleaned = measurements[~np.isnan(measurements)]               # ~ মানে উল্টো: যেগুলো NaN নয় সেগুলো রাখো
print("After removing NaN:", cleaned)


# 20. A tiny machine-learning style example
# বাংলা: ছোট্ট ML উদাহরণ: Feature (X) দিয়ে Target (y) অনুমান করা
section("20. MINI ML EXAMPLE: FEATURES AND TARGET")

# Each row is one student; columns are study hours and attendance percentage.
# প্রতিটা row একজন ছাত্র; column দুটো হলো পড়ার ঘণ্টা ও উপস্থিতির শতাংশ।
X = np.array([
    [2.0, 60.0],
    [4.0, 75.0],
    [6.0, 80.0],
    [8.0, 95.0],
])
y = np.array([45, 60, 75, 90])    # target: প্রতিটা ছাত্রের নম্বর (যা মডেল অনুমান করতে শিখবে)

print("Feature matrix X:\n", X)
print("Target vector y:", y)
print("Number of samples:", X.shape[0])      # sample সংখ্যা = row সংখ্যা (৪ জন ছাত্র)
print("Number of features:", X.shape[1])     # feature সংখ্যা = column সংখ্যা (২টা)
print("Study hours column:", X[:, 0])        # সব row-এর প্রথম column
print("Attendance column:", X[:, 1])         # সব row-এর দ্বিতীয় column
print("Average of each feature:", X.mean(axis=0))   # প্রতিটা feature-এর গড়

print("\nAll NumPy array examples completed successfully!")
