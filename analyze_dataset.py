import os
import matplotlib.pyplot as plt

DATASET_PATH = "objects_cleaned"

def count_images_in_folder(folder_path):
    count = 0
    for root, _, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                count += 1
    return count

def analyze_dataset(path):
    class_counts = {}

    for class_name in os.listdir(path):
        class_path = os.path.join(path, class_name)

        if not os.path.isdir(class_path):
            continue

        count = count_images_in_folder(class_path)
        class_counts[class_name] = count

    return class_counts


def print_stats(class_counts):
    values = list(class_counts.values())

    total_classes = len(values)
    total_images = sum(values)
    avg = total_images / total_classes if total_classes > 0 else 0

    print("=== Общая статистика ===")
    print(f"Количество классов: {total_classes}")
    print(f"Общее число изображений: {total_images}")
    print(f"Среднее на класс: {avg:.2f}")
    print(f"Минимум: {min(values)}")
    print(f"Максимум: {max(values)}")

    print("\n=== Проблемные классы (<100 изображений) ===")
    for k, v in class_counts.items():
        if v < 100:
            print(f"{k}: {v}")


def plot_distribution(class_counts):
    values = list(class_counts.values())

    plt.figure()
    plt.hist(values, bins=20)
    plt.xlabel("Количество изображений в классе")
    plt.ylabel("Количество классов")
    plt.title("Распределение изображений по классам")
    plt.show()


if __name__ == "__main__":
    class_counts = analyze_dataset(DATASET_PATH)

    print_stats(class_counts)
    plot_distribution(class_counts)