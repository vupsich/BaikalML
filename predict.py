import torch
import timm
from PIL import Image
from torchvision import datasets, transforms

# =========================
# НАСТРОЙКИ
# =========================

MODEL_NAME = "efficientnet_b0"
MODEL_PATH = "plant_model.pth"

TRAIN_DIR = "dataset/train"
IMAGE_PATH = "images_for_test/pihtasib.jpg"   # сюда можно вставить свою картинку
# 552e00529e25331fc8aa11d9cd252142.jpg
# 743129_964c277c.jpg



IMAGE_SIZE = 224

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# ЗАГУЗКА КЛАССОВ
# =========================

train_dataset = datasets.ImageFolder(TRAIN_DIR)

class_names = train_dataset.classes
idx_to_class = {i: name for i, name in enumerate(class_names)}

# =========================
# ТРАНСФОРМАЦИЯ (как при val)
# =========================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =========================
# МОДЕЛЬ
# =========================

model = timm.create_model(
    MODEL_NAME,
    pretrained=False,
    num_classes=len(class_names)
)

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# =========================
# ПРЕДСКАЗАНИЕ
# =========================

img = Image.open(IMAGE_PATH).convert("RGB")
img = transform(img).unsqueeze(0).to(device)

with torch.no_grad():
    outputs = model(img)
    probs = torch.softmax(outputs, dim=1)

    top_probs, top_idxs = torch.topk(probs, k=3)

print("\n===== ТОП-3 ПРЕДСКАЗАНИЯ =====\n")

for i in range(3):
    idx = top_idxs[0][i].item()
    prob = top_probs[0][i].item()

    class_name = idx_to_class[idx]

    print(f"{i+1}. {class_name} — {prob:.2%}")