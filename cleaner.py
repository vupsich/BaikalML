import os
import shutil
import torch
import clip
from PIL import Image

# =========================================
# НАСТРОЙКИ
# =========================================

SOURCE_DATASET = "objects_edit"
CLEAN_DATASET = "objects_cleaned"
TRASH_DATASET = "objects_trash"

VALID_EXT = (".jpg", ".jpeg", ".png", ".webp")

GOOD_THRESHOLD = 0.245
BAD_THRESHOLD = 0.255
MARGIN = 0.015

# =========================================
# DEVICE
# =========================================

device = "cuda" if torch.cuda.is_available() else "cpu"
print("DEVICE:", device)

# =========================================
# CLIP
# =========================================

model, preprocess = clip.load("ViT-B/32", device=device)

# =========================================
# PROMPTS
# =========================================

good_prompts = [
    "a photo of a plant",
    "a flower",
    "green leaves",
    "a plant in nature",
    "botanical photography",
    "wild vegetation",
    "a close-up plant",
    "tree branches",
    "grass",
    "forest plant",
    "a natural outdoor photo",
    "plant foliage",
]

bad_prompts = [
    "a ruler",
    "a measuring tape",
    "a person",
    "human portrait",
    "a building",
    "text on image",
    "document",
    "screenshot",
    "meme",
    "a blurry image",
    "a car",
    "an animal",
    "an indoor object",
    "a map",
    "tool equipment",
]

text = clip.tokenize(good_prompts + bad_prompts).to(device)

with torch.no_grad():
    text_features = model.encode_text(text)
    text_features /= text_features.norm(dim=-1, keepdim=True)

# =========================================
# СОЗДАНИЕ ПАПОК
# =========================================

os.makedirs(CLEAN_DATASET, exist_ok=True)
os.makedirs(TRASH_DATASET, exist_ok=True)

# =========================================
# СЧЁТЧИКИ
# =========================================

total_good = 0
total_trash = 0
total_uncertain = 0

# =========================================
# ОБХОД КЛАССОВ
# =========================================

classes = [
    d for d in os.listdir(SOURCE_DATASET)
    if os.path.isdir(os.path.join(SOURCE_DATASET, d))
]

for class_name in classes:

    print(f"\n=== CLASS: {class_name} ===")

    class_input_path = os.path.join(SOURCE_DATASET, class_name)

    class_clean_path = os.path.join(CLEAN_DATASET, class_name)
    class_trash_path = os.path.join(TRASH_DATASET, class_name)

    os.makedirs(class_clean_path, exist_ok=True)
    os.makedirs(class_trash_path, exist_ok=True)

    files = os.listdir(class_input_path)

    class_good = 0
    class_trash = 0
    class_uncertain = 0

    for file in files:

        if not file.lower().endswith(VALID_EXT):
            continue

        file_path = os.path.join(class_input_path, file)

        try:

            image = preprocess(
                Image.open(file_path).convert("RGB")
            ).unsqueeze(0).to(device)

            with torch.no_grad():

                image_features = model.encode_image(image)
                image_features /= image_features.norm(dim=-1, keepdim=True)

                similarity = (image_features @ text_features.T)[0]

            good_scores = similarity[:len(good_prompts)]
            bad_scores = similarity[len(good_prompts):]

            best_good = torch.max(good_scores).item()
            best_bad = torch.max(bad_scores).item()

            # =========================================
            # ХОРОШО
            # =========================================

            if (
                best_good > GOOD_THRESHOLD
                and best_good > best_bad + MARGIN
            ):

                shutil.copy2(
                    file_path,
                    os.path.join(class_clean_path, file)
                )

                class_good += 1
                total_good += 1

            # =========================================
            # ПЛОХО
            # =========================================

            elif (
                best_bad > BAD_THRESHOLD
                and best_bad > best_good + MARGIN
            ):

                shutil.copy2(
                    file_path,
                    os.path.join(class_trash_path, file)
                )

                class_trash += 1
                total_trash += 1

            # =========================================
            # НЕОПРЕДЕЛЕННЫЙ РЕЗУЛЬТАТ
            # =========================================

            else:

                # пока uncertain считаем good, чтобы не потерять данные

                shutil.copy2(
                    file_path,
                    os.path.join(class_clean_path, file)
                )

                class_uncertain += 1
                total_uncertain += 1

        except Exception as e:
            print(f"Ошибка {file}: {e}")

    print(
        f"GOOD: {class_good} | "
        f"TRASH: {class_trash} | "
        f"UNCERTAIN: {class_uncertain}"
    )

# =========================================
# ИТОГИ
# =========================================

print("\n=========== DONE ===========")
print("TOTAL GOOD:", total_good)
print("TOTAL TRASH:", total_trash)
print("TOTAL UNCERTAIN:", total_uncertain)