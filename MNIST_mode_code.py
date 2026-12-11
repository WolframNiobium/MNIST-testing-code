# imoprt necessary library

import time
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from keras.datasets import mnist
from keras.models import Sequential
from keras.layers import Dense
from keras.layers import Input 
from keras.utils import to_categorical
from keras.utils import set_random_seed
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay


set_random_seed(1234)

def read_data(file_name):
    dff = pd.read_csv(file_name)
    df = pd.DataFrame({'bitstr': dff.columns[1:],'value': dff.iloc[4].tolist()[1:]})
    df['bitstr'] = df['bitstr'].apply(lambda x: x[11:15])
    df['rank'] = df.groupby('bitstr')['value'].rank(method='first', ascending=False)
    df['label'] = df['rank'].apply(lambda x: 'mean' if x== 1 else 'error')
    df2 = df[df['label'] == 'mean']
    dic_value = dict(zip(df2['bitstr'], df2['value']))
    dic_error_bar = dict(zip(
        df.loc[df['label'] == 'error', 'bitstr'],
        df.loc[df['label'] == 'error', 'value']))
    print(df['bitstr'].unique())
    return dic_value,dic_error_bar


# Function to dynamically calculate trimming boundaries
def calculate_trim_bounds(image, row_origin=28, col_origin=28, row_new=24, col_new=20):

# Find non-zero value in the box
    rows = np.any(image !=0, axis=1)
    cols = np.any(image !=0, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]] #花式索引，找出具体的位置
    cmin, cmax = np.where(cols)[0][[0, -1]]

    if  (rmax - rmin + 1 <= row_new) and (cmax - cmin + 1 <= col_new):
        row_center = (rmax + rmin) // 2
        col_center = (cmax + cmin) // 2
        top_trim = row_center - row_new//2 + 1
        bottom_trim = row_center + row_new//2 + 1
        if top_trim < 0:
            bottom_trim -= top_trim
            top_trim = 0
        if bottom_trim > row_origin:
            top_trim -= bottom_trim - row_origin
            bottom_trim = row_origin
        left_trim = col_center - col_new//2 + 1
        right_trim = col_center + col_new//2 + 1
        if left_trim < 0:
            right_trim -= left_trim
            left_trim = 0
        if right_trim > col_origin:
            left_trim -= right_trim - col_origin
            right_trim = col_origin
    else:
        return None
    
    return top_trim, bottom_trim, left_trim, right_trim

    
# Trimming the array
def trimming(arr):
    res = []
    ind = []

    for i, image in enumerate (arr):
        top_trim, bottom_trim, left_trim, right_trim = calculate_trim_bounds(image)
        if top_trim:
            ind.append(i)
            res.append(image[top_trim:bottom_trim, left_trim:right_trim])
    
    res = np.array(res)

    return ind, res

# Transform 22x20 array to 22x5 array using dictionary mapping
def transform_array(arr):
    l = len(arr)
    arr = ''.join(arr.astype('str'))
    transformed_arr = np.zeros(l//4, dtype=float)
    for i in range(0, l, 4):
        bitstr = arr[i:i+4]  # Get every 4 values in the column
        transformed_arr[int(i / 4)] = np.random.normal(dic_value[bitstr], dic_error_bar[bitstr])
    return transformed_arr

# Start timer before the execution of the main code block
start_time = time.time() 

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Input file")   # argparse
    parser.add_argument('file_name', type=str, help="file name")
    
    # Parse arguments
    args, unknown = parser.parse_known_args()

    # Track time for read_data function
    read_start_time: float = time.time()
    dic_value, dic_error_bar = read_data(args.file_name)
    read_end_time = time.time()

    print('-------------------------')
    print('Data:')
    print(dic_value)
    print('Error:')
    print(dic_error_bar)
    print('-------------------------')
    print(f"Data read time: {read_end_time - read_start_time:.2f} seconds.")    # Load the MNIST dataset
    
# Load the MNIST.npz    
    
load_start_time = time.time()
path = 'mnist.npz'
with np.load(path, allow_pickle=True) as f:
    X_train, y_train = f['x_train'], f['y_train']
    X_test, y_test = f['x_test'], f['y_test']
load_end_time = time.time()

print('MNIST data loaded successfully.')
print(f"MNIST loading time: {load_end_time - load_start_time:.2f} seconds.")

print('Data Preprocessing.....')
preprocess_start_time = time.time()

train_ind, Xt_train = trimming(X_train)
yt_train = y_train[train_ind]
test_ind, Xt_test = trimming(X_test)
yt_test = y_test[test_ind]

# Show comparison: Original vs Trimmed
plt.figure(figsize=(6,3))

plt.subplot(1,2,1)
plt.imshow(X_train[0], cmap='gray')
plt.title("Original MNIST")
plt.axis('off')

plt.subplot(1,2,2)
plt.imshow(Xt_train[0], cmap='gray')
plt.title("Trimmed MNIST")
plt.axis('off')

plt.savefig("mnist_trim_comparison.png", dpi=300)
plt.show()

plt.figure(figsize=(6,6))

for i in range(9):
    plt.subplot(3,3,i+1)
    plt.imshow(Xt_train[i], cmap='gray')
    plt.axis('off')

plt.savefig("trimmed_mnist_grid.png", dpi=300)
plt.show()


train_size, test_size = 40000, 8000
Xt_train = Xt_train[:train_size]
yt_train = yt_train[:train_size]
Xt_test = Xt_test[:test_size]
yt_test = yt_test[:test_size]

Xt_train = np.where(Xt_train > 128, 1, 0)
Xt_test = np.where(Xt_test > 128, 1, 0)

# Show comparison: Before and After Binarization
plt.figure(figsize=(6,3))

plt.subplot(1,2,1)
plt.imshow(Xt_train[0], cmap='gray')
plt.title("Before Binarization")
plt.axis('off')

plt.subplot(1,2,2)
plt.imshow(Xt_train[0], cmap='gray')
plt.title("Binary MNIST")
plt.axis('off')

plt.savefig("mnist_binary_comparison.png", dpi=300)
plt.show()

# Flatten the images to a 1D vector pixels
num_pixels = Xt_train[0].shape[0] * Xt_train[0].shape[1]
X_train = Xt_train.reshape(len(Xt_train), num_pixels).astype('int16')
X_test = Xt_test.reshape(len(Xt_test), num_pixels).astype('int16')

# After dimension reduction: use the 110 4-bit strings (Use this one or the one below, not at the same time)
x_train = [transform_array(arr) for arr in X_train]
x_test = [transform_array(arr) for arr in X_test]

# Before dimension reduction: using the original 440 pixels (Use this one or the one below, not at the same time)
# x_train = X_train
# x_test = X_test

print(f"Training image size: {len(x_train[0])}")
print(f"Example training image value: {x_train[0]}")

# One-hot encode the target variables
y_train = to_categorical(yt_train)
y_test = to_categorical(yt_test)

x_train = np.array(x_train)
x_test = np.array(x_test)

y_train = np.array(y_train)
y_test = np.array(y_test)

x_val, x_final_test, y_val, y_final_test = train_test_split(x_test, y_test, test_size=0.5, random_state=42)

print(len(x_train))
print(len(x_val))
print(len(x_final_test))

preprocess_end_time = time.time()
print(f"Data preprocessing time: {preprocess_end_time - preprocess_start_time:.2f} seconds.")

print('Modeling...')
model_start_time = time.time()

# Define the model
num_classes = y_train.shape[1]
model = Sequential()
model.add(Input(shape=(len(x_train[0]),)))
model.add(Dense(num_classes, activation='softmax')) # , input_dim= len(x_train[0])

# Compile the model
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Fit the model
hist = model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=20, batch_size=200, verbose=2)

# Access the training history
history_dict = hist.history

history_df = pd.DataFrame(history_dict)

# Save the DataFrame to a CSV
history_df.to_csv(f'{args.file_name[:-4]}_training_epoch_history.csv', index=False)

scores = model.evaluate(x_final_test, y_final_test, verbose=0)

model_end_time = time.time()
print(f"Model training and evaluation time: {model_end_time - model_start_time:.2f} seconds.")

print('------------ Result ----------')
print("Accuracy: %.2f%%" % (scores[1] * 100))

y_pred = model.predict(x_final_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_final_test, axis=1)

# Confusion matrix
cm = confusion_matrix(y_true, y_pred_classes)

print("------------ Confusion Matrix ------------")
print(cm)

np.savetxt("{0}_accuracy_{1}%_confusion_matrix.csv".format(args.file_name[:-4], round(scores[1] * 100, 2)), cm, fmt="%d", delimiter=",")
print("Confusion matrix saved in file {0}_accuracy_{1}%_confusion_matrix.csv".format(args.file_name[:-4], round(scores[1] * 100, 2)))


# End timer after the execution of the main code block
end_time = time.time()
total_time = end_time - start_time
print(f"Total execution time: {total_time:.2f} seconds.")
