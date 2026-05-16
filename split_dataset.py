import os
import shutil
import random

# =====================================
# НАСТРОЙКИ
# =====================================

SOURCE_DIR = "objects_cleaned"
TARGET_DIR = "dataset"

SPLIT_RATIOS = {
    "train": 0.7,
    "val": 0.15,
    "test": 0.15
}

# минимальное количество изображений для участия класса в обучении
MIN_IMAGES_PER_CLASS = 10

VALID_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".webp"
)

# =====================================
# ПРОВЕРКА ФАЙЛА
# =====================================

def is_image(file_name):

    return file_name.lower().endswith(
        VALID_EXTENSIONS
    )

# =====================================
# СОЗДАНИЕ ПАПОК
# =====================================

def create_dirs(base_path, class_names):

    for split in SPLIT_RATIOS.keys():

        split_path = os.path.join(
            base_path,
            split
        )

        os.makedirs(split_path, exist_ok=True)

        for cls in class_names:

            path = os.path.join(
                split_path,
                cls
            )

            os.makedirs(path, exist_ok=True)

# =====================================
# ОСНОВНОЙ SPLIT
# =====================================

def split_dataset():

    # =====================================
    # ПОЛУЧЕНИЕ КЛАССОВ
    # =====================================

    class_names = [

        d for d in os.listdir(SOURCE_DIR)

        if os.path.isdir(
            os.path.join(SOURCE_DIR, d)
        )
    ]

    valid_classes = []

    skipped_classes = []

    # =====================================
    # ФИЛЬТРАЦИЯ МАЛЕНЬКИХ КЛАССОВ
    # =====================================

    print("\n===== ANALYZE CLASSES =====")

    for cls in class_names:

        class_path = os.path.join(
            SOURCE_DIR,
            cls
        )

        images = [

            f for f in os.listdir(class_path)

            if is_image(f)
        ]

        total = len(images)

        if total < MIN_IMAGES_PER_CLASS:

            skipped_classes.append(
                (cls, total)
            )

            print(
                f"[SKIP] {cls} "
                f"-> {total} images"
            )

            continue

        valid_classes.append(cls)

    print(
        f"\nVALID CLASSES: {len(valid_classes)}"
    )

    print(
        f"SKIPPED CLASSES: {len(skipped_classes)}"
    )

    # =====================================
    # СОЗДАНИЕ ПАПОК
    # =====================================

    create_dirs(
        TARGET_DIR,
        valid_classes
    )

    # =====================================
    # SPLIT
    # =====================================

    print("\n===== SPLIT DATASET =====")

    for cls in valid_classes:

        class_path = os.path.join(
            SOURCE_DIR,
            cls
        )

        images = [

            f for f in os.listdir(class_path)

            if is_image(f)
        ]

        random.shuffle(images)

        total = len(images)

        # =====================================
        # ВЫЧИСЛЕНИЕ SPLIT
        # =====================================

        train_count = max(
            1,
            int(total * SPLIT_RATIOS["train"])
        )

        val_count = max(
            1,
            int(total * SPLIT_RATIOS["val"])
        )

        test_count = (
            total
            - train_count
            - val_count
        )

        # если test стал 0
        if test_count < 1:

            test_count = 1

            train_count -= 1

        # =====================================
        # РАЗДЕЛЕНИЕ
        # =====================================

        train_files = images[:train_count]

        val_files = images[
            train_count:
            train_count + val_count
        ]

        test_files = images[
            train_count + val_count:
        ]

        # =====================================
        # ЛОГ
        # =====================================

        print(f"\nКласс: {cls}")

        print(
            f"Всего: {total} | "
            f"train: {len(train_files)} | "
            f"val: {len(val_files)} | "
            f"test: {len(test_files)}"
        )

        # =====================================
        # КОПИРОВАНИЕ
        # =====================================

        for split_name, file_list in zip(

            ["train", "val", "test"],

            [train_files, val_files, test_files]

        ):

            for file in file_list:

                src = os.path.join(
                    class_path,
                    file
                )

                dst = os.path.join(
                    TARGET_DIR,
                    split_name,
                    cls,
                    file
                )

                try:

                    shutil.copy2(src, dst)

                except Exception as e:

                    print(
                        f"Ошибка копирования "
                        f"{file}: {e}"
                    )

    # =====================================
    # ИТОГИ
    # =====================================

    print("\n===== FINISHED =====")

    print(
        f"Классов для обучения: "
        f"{len(valid_classes)}"
    )

    print(
        f"Пропущено маленьких классов: "
        f"{len(skipped_classes)}"
    )

if __name__ == "__main__":

    split_dataset()