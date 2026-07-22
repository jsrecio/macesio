from ase.io import read, write
import numpy as np

INFILE = "dataset_SiO2_filtered.extxyz"
TRAIN_OUT = "SiO2_train.extxyz"
TEST_OUT  = "SiO2_test.extxyz"

seed = 123
test_fraction = 0.10  # 10%

db = read(INFILE, ":")
n = len(db)

idx = np.arange(n)
rng = np.random.default_rng(seed)
rng.shuffle(idx)

n_test = int(round(test_fraction * n))
test_idx = idx[:n_test]
train_idx = idx[n_test:]

train = [db[i] for i in train_idx]
test  = [db[i] for i in test_idx]

write(TRAIN_OUT, train, format="extxyz")
write(TEST_OUT,  test,  format="extxyz")

print("Total:", n)
print("Train:", len(train))
print("Test :", len(test))
