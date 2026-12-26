import os
import torch

BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset 1 Paths (original binary lesion dataset, 323 images: 257/33/33)
DS1_ORIGINAL_BENIGN = r'C:\Users\Shrizon\Desktop\Oral\Oral v2\Dataset 1\original_data\benign_lesions'
DS1_ORIGINAL_MALIGNANT = r'C:\Users\Shrizon\Desktop\Oral\Oral v2\Dataset 1\original_data\malignant_lesions'

# New Leak-Free Dataset 2 Paths (pre-split BEFORE augmentation: 2,469 / 823 / 823)
DS2_ROOT = r'C:\Users\Shrizon\Desktop\Oral\Dataset 2 Augmented 60-20-20'
DS2_TRAINING = os.path.join(DS2_ROOT, 'Training')
DS2_VALIDATION = os.path.join(DS2_ROOT, 'Validation')
DS2_TESTING = os.path.join(DS2_ROOT, 'Testing')
DS2_MANIFEST = os.path.join(DS2_ROOT, 'manifest.csv')

# Dataset configuration
DS2_CLASSES = ['CaS', 'CoS', 'Gum', 'MC', 'OC', 'OLP', 'OT']
MALIGNANT_SUBTYPES = ['MC', 'OC', 'CaS']          # Original manuscript mapping
MALIGNANT_SUBTYPES_CLINICAL = ['MC', 'OC']        # Clinically justified mapping (CaS = benign aphthous ulcer)
NUM_SUBTYPES = len(DS2_CLASSES)

# Model configuration
IMG_SIZE = 224
BATCH_SIZE = 64
NUM_WORKERS = 4
BACKBONE = 'custom_efficientnet_v2'
DROPOUT = 0.5
USE_PRETRAINED = False
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Training configuration (exact baseline recipe)
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
NUM_EPOCHS = 200
SEED = 42

SCHEDULER_TYPE = 'cosine'
SCHEDULER_PATIENCE = 5
SCHEDULER_FACTOR = 0.5
SCHEDULER_STEP_SIZE = 10
SCHEDULER_GAMMA = 0.95

EARLY_STOPPING = True
EARLY_STOPPING_PATIENCE = 15
EARLY_STOPPING_MIN_DELTA = 1e-4

SAVE_DIR = os.path.join(BASE_PATH, 'results', BACKBONE)
BEST_MODEL_PATH = os.path.join(SAVE_DIR, 'best_model.pth')
HISTORY_PLOT_PATH = os.path.join(SAVE_DIR, 'training_history.png')
CONFUSION_MATRIX_PATH = os.path.join(SAVE_DIR, 'confusion_matrices.png')
