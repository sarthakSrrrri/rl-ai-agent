import pickle

# Replace 'your_file.pkl' with the actual path to your .pkl file
with open('q_table.pkl', 'rb') as f:
    data = pickle.load(f)

# Now you can inspect the 'data' object
print(data[0,1])