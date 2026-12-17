from datasets import load_dataset

print("Загрузка датасета SynSpill...")

ds = load_dataset("sochastic/SynSpill")

print("\nДатасет успешно загружен!")
print(ds)

for split in ds:
    print(f"\n{split}: {len(ds[split])} изображений")
    print("Пример записи:")
    print(ds[split][0])