SEED = 42
REPEATS = 5

EPOCHS_LIST = [5, 10, 20]

BATCH_SIZES = [
    16384,
    32768,
    60000
]

LEARNING_RATE = 0.001

LAYERS = [784, 1024, 10]

INIT_METHOD = "he"
INIT_DISTRIBUTION = "normal"

TRAIN_DATA_PATH = "data/mnist_train.csv"
TEST_DATA_PATH = "data/mnist_test.csv"

RESULT_DIR = "benchmarks/results"
RESULT_FILE = "fixed_epochs.csv"

WARMUP_STEPS = 20