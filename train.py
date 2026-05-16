import os
import timm
import torch

from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from PIL import Image

# =========================================
# НАСТРОЙКИ
# =========================================

DATASET_DIR = "dataset"

TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR = os.path.join(DATASET_DIR, "val")
TEST_DIR = os.path.join(DATASET_DIR, "test")

NEW_IMAGE_PATH = "images_for_test/33-1-768x559.jpg"

MODEL_NAME = "efficientnet_b0"

BATCH_SIZE = 16
NUM_EPOCHS = 10
LEARNING_RATE = 0.0003

IMAGE_SIZE = 224

MODEL_SAVE_PATH = "plant_model.pth"

# =========================================
# РАЗВИЛКА ПО CPU ИЛИ ВИДЕОКАРТЕ С CUDA ЯДРАМИ
# =========================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"\nDEVICE: {device}")

# =========================================
# АУГМЕНТАЦИЯ (в отчете описано)
# =========================================

train_transform = transforms.Compose([

    transforms.Resize((256, 256)),

    # случайный кроп
    transforms.RandomResizedCrop(
        IMAGE_SIZE,
        scale=(0.8, 1.0)
    ),

    # горизонтальное отражение
    transforms.RandomHorizontalFlip(p=0.5),

    # поворот
    transforms.RandomRotation(40),

    # аффинные преобразования
    transforms.RandomAffine(
        degrees=0,
        translate=(0.2, 0.2),
        scale=(0.8, 1.2),
        shear=10
    ),

    # яркость / контраст
    transforms.ColorJitter(
        brightness=0.3,
        contrast=0.3,
        saturation=0.2
    ),

    transforms.ToTensor(),

    # нормализация под ImageNet
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =========================================
# ДАТАСЕТЫ (ВЫБОРКИ)
# =========================================

train_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    VAL_DIR,
    transform=val_transform
)

test_dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=val_transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

num_classes = len(train_dataset.classes)

print(f"\nКлассов: {num_classes}")
print(f"Train images: {len(train_dataset)}")
print(f"Val images: {len(val_dataset)}")
print(f"Test images: {len(test_dataset)}")

# =========================================
# МОДЕЛЬ (MODEL_NAME менять сверху)
# =========================================

model = timm.create_model(
    MODEL_NAME,
    pretrained=True,
    num_classes=num_classes
)

model.to(device)

print(f"\nMODEL: {MODEL_NAME}")

# =========================================
# LOSS / OPTIMIZER
# =========================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# =========================================
# TRAIN
# =========================================

best_val_acc = 0.0

print("\n===== TRAIN START =====\n")

for epoch in range(NUM_EPOCHS):

    # =========================
    # TRAIN MODE
    # =========================

    model.train()

    train_loss = 0.0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        loss = criterion(outputs, labels)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

    avg_train_loss = train_loss / len(train_loader)

    # =========================
    # ВАЛИДАЦИЯ
    # =========================

    model.eval()

    val_loss = 0.0

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)

            correct += (preds == labels).sum().item()

            total += labels.size(0)

    avg_val_loss = val_loss / len(val_loader)

    val_acc = correct / total

    # =========================
    # СОХРАНЕНИЕ ЛУЧШЕЙ МОДЕЛИ
    # =========================

    if val_acc > best_val_acc:

        best_val_acc = val_acc

        torch.save(
            model.state_dict(),
            MODEL_SAVE_PATH
        )

        print("Лучшая модель сохранена")

    # =========================
    # лог
    # =========================

    print(
        f"Epoch {epoch+1}/{NUM_EPOCHS} | "
        f"Train Loss: {avg_train_loss:.4f} | "
        f"Val Loss: {avg_val_loss:.4f} | "
        f"Val Acc: {val_acc:.4f}"
    )

print("\n===== ОБУЧЕНИЕ ЗАКОНЧЕНО =====")

print(f"\nBest Val Accuracy: {best_val_acc:.4f}")

# =========================================
# тестирование (тут сразу после обучения 1 раз, а в файле predict.py можно делать тесты уже когда получены веса)
# =========================================

print("\n===== ТЕСТИРОВАНИЕ =====")

model.load_state_dict(
    torch.load(MODEL_SAVE_PATH)
)

model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        preds = torch.argmax(outputs, dim=1)

        correct += (preds == labels).sum().item()

        total += labels.size(0)

test_acc = correct / total

print(f"\nTEST ACCURACY: {test_acc:.4f}")

# =========================================
# ПРЕДСКАЗАНИЕ ОДНОЙ КАРТИНКИ
# =========================================

print("\n===== ПРЕДСКАЗАНИЕ =====")

img = Image.open(NEW_IMAGE_PATH).convert("RGB")

img = val_transform(img)

img = img.unsqueeze(0).to(device)

with torch.no_grad():

    output = model(img)

    pred = torch.argmax(output, dim=1)

predicted_class = train_dataset.classes[pred.item()]

print(f"\nПредсказанный класс: {predicted_class}")