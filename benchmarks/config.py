from jomlp.activations import ReLU, Softmax

SEED = 42
REPEATS = 5

EPOCHS_LIST = [10, 20, 50]

BATCH_SIZES = [
    256,
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    32768
]

LEARNING_RATE = 0.001

LAYERS = [784, 1024, 512, 256, 128, 10]
ACTIVATIONS = [ReLU(), ReLU(), ReLU(), ReLU(), Softmax()]

INIT_METHOD = "he"
INIT_DISTRIBUTION = "normal"

TRAIN_DATA_PATH = "data/mnist_train.csv"
TEST_DATA_PATH = "data/mnist_test.csv"

RESULT_DIR = "benchmarks/results"
RESULT_FILE = "fixed_epochs.csv"

WARMUP_STEPS = 20