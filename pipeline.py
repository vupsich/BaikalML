import os

# ===== НАСТРОЙКИ =====
RUN_PARSER = False   # ставьте True, если хотите качать данные, подключать CLIP и т.д.
RUN_CLEANER = False
RUN_FLATTEN = False
RUN_ANALYSIS = False
RUN_SPLIT = False
RUN_TRAIN = True # так как ваша задача как студентов - протестировать другие модели - работает только train,
                 # т.к. датасет (папка dataset) уже сформирован предыдущими этапами.
                 # Но исходный (грязный) датасет есть (папка objects), можете проделать все предыдущие этапы
                 # и вы получите ту же папку dataset. Парсер включать не нужно никогда, данных достаточно

print("\n===== PIPELINE START =====\n")


# ===== 1. PARSER =====
if RUN_PARSER:
    print("=== Шаг 1: Парсер ===")
    os.system("python parser.py")


# ===== 2. FLATTEN =====
if RUN_FLATTEN:
    print("=== Шаг 2: Сплющивание датасета ===")
    os.system("python flatten_dataset.py")


# ===== 3. CLEANER =====
if RUN_CLEANER:
    print("=== Шаг 3: Очистка данных ===")
    os.system("python cleaner.py")


# ===== 4. ANALYSIS =====
if RUN_ANALYSIS:
    print("=== Шаг 4: Анализ датасета ===")
    os.system("python analyze_dataset.py")


# ===== 5. SPLIT =====
if RUN_SPLIT:
    print("=== Шаг 5: Разделение датасета ===")
    os.system("python split_dataset.py")


# ===== 6. TRAIN =====
if RUN_TRAIN:
    print("=== Шаг 6: Обучение модели ===")
    os.system("python train.py")


print("\n===== PIPELINE FINISHED =====")