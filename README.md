# Выполнил Соломонов ЕЮ, 2 курс, МНАД, eysolomonov@edu.hse.ru, @esolomonov

Скринкаст с демонстрацией работы агента и файл .env доступны по [ссылке](https://disk.360.yandex.ru/d/Sa8lbm_yVN1d2g). В видеозаписи представлены основные функциональные возможности разработанного решения.

# Запуск агента:

1. Склонировать репозиторий в пустую директорию.
```bash
git clone https://github.com/Qwertymegaforce/AIDev_eysolomonov.git .
```

2. Создать и активировать виртуальное окружение.

```bash
python -m venv venv
```

- Linux:
```bash
source .venv/bin/activate
```

- Windows:
```powershell
venv\Scripts\Activate
```

3. Установить зависимости Python.
```bash
pip install -r requirements.txt
```

4. Переместить файл .env из облачного хранилища в корень проекта.

5. Запустить агента.

- Основной агент:
```bash
python -m agents.main_agent.main 
```

- Дополнительный агент:
```bash
python -m agents.custom_agent_1.main
```