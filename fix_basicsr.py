"""
basicsr 1.4.2 импортирует `torchvision.transforms.functional_tensor`, который
убрали в новых версиях torchvision (0.17+) — из-за этого `import basicsr`
падает с ModuleNotFoundError. Патчим импорт на актуальный.
Запустить один раз после `pip install -r requirements.txt`.
"""

import os
import site

OLD_IMPORT = "from torchvision.transforms.functional_tensor import rgb_to_grayscale"
NEW_IMPORT = "from torchvision.transforms.functional import rgb_to_grayscale"


def find_degradations_py():
    for base in site.getsitepackages() + [site.getusersitepackages()]:
        candidate = os.path.join(base, "basicsr", "data", "degradations.py")
        if os.path.exists(candidate):
            return candidate
    return None


def main():
    path = find_degradations_py()
    if not path:
        print("Не нашёл basicsr/data/degradations.py — basicsr установлен?")
        return

    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    if NEW_IMPORT in content:
        print("Уже пропатчено:", path)
        return

    if OLD_IMPORT not in content:
        print("Строка для замены не найдена — возможно, другая версия basicsr:", path)
        return

    content = content.replace(OLD_IMPORT, NEW_IMPORT)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    print("Пропатчено:", path)


if __name__ == "__main__":
    main()
