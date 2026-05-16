import os
import shutil

SOURCE_DIR = "objects"
TARGET_DIR = "objects_edit"

def is_image(file_name):
    return file_name.lower().endswith(('.jpg', '.jpeg', '.png'))

def flatten_dataset(source, target):
    if not os.path.exists(target):
        os.makedirs(target)

    for class_name in os.listdir(source):
        class_path = os.path.join(source, class_name)

        if not os.path.isdir(class_path):
            continue

        target_class_path = os.path.join(target, class_name)
        os.makedirs(target_class_path, exist_ok=True)

        print(f"\nОбрабатываем класс: {class_name}")

        file_counter = 0

        for root, _, files in os.walk(class_path):
            for file in files:
                if not is_image(file):
                    continue

                src_file = os.path.join(root, file)

                # чтобы не было перезаписи одинаковых имён
                new_name = f"{file_counter}_{file}"
                dst_file = os.path.join(target_class_path, new_name)

                try:
                    shutil.copy2(src_file, dst_file)
                    file_counter += 1
                except Exception as e:
                    print(f"Ошибка копирования {src_file}: {e}")

        print(f"Скопировано изображений: {file_counter}")


if __name__ == "__main__":
    flatten_dataset(SOURCE_DIR, TARGET_DIR)
    print("\nГотово. Датасет сплющен в папку objects_edit")