# Discord Boss Respawn Tracker Bot

Асинхронный Discord-бот для отслеживания таймингов респа игровых боссов по скриншотам (Gemini Vision API) и вручную.

## Возможности
- Автоматическое распознавание скриншотов в указанном канале (очередь `asyncio.Queue` с паузой 4с, Structured Outputs через `google-genai`, фолбэк `gemini-2.5-flash` -> `gemini-2.5-flash-lite` при 429).
- Учет часового пояса (`Europe/Kyiv` по умолчанию) и корректный переход через полночь.
- Кнопка **«Исправить время»** с модальным окном под сообщениями бота (работает даже после перезапуска).
- Напоминания перед респом и автопродление пропущенных циклов в фоне каждые 30 секунд.
- Слэш-команды с нечетким RU/EN автокомплитом (`rapidfuzz`):
  - `/kill <boss> [time]` — ручной ввод убийства
  - `/respawns [limit] [group_by_hour]` — расписание ближайших респов
  - `/boss_add`, `/boss_edit`, `/boss_remove`, `/boss_list [region]` — управление справочником боссов (`Manage Guild`)

## Подготовка Discord-бота
1. В [Discord Developer Portal](https://discord.com/developers/applications) создайте приложение и бота.
2. В разделе **Bot** включите **Message Content Intent** (нужно для чтения вложений-скриншотов).
3. Пригласите бота на сервер со скоупами `bot` и `applications.commands` и правами:
   - View Channels, Send Messages, Embed Links, Read Message History, Add Reactions.

## Установка и запуск на Ubuntu (venv + systemd)

```bash
# 1. Установите Python 3.11+ и venv (если не установлены)
sudo apt update
sudo apt install -y python3 python3-venv python3-pip

# 2. Разместите проект (например, в /opt/boss-tracker-bot)
sudo mkdir -p /opt/boss-tracker-bot
sudo chown $USER:$USER /opt/boss-tracker-bot
cd /opt/boss-tracker-bot

# Скопируйте файлы проекта в /opt/boss-tracker-bot

# 3. Создайте виртуальное окружение и установите зависимости
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 4. Настройте конфигурацию
cp .env.example .env
nano .env