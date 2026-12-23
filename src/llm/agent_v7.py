import os
import sys
import json
import urllib.request
import urllib.error
from dotenv import load_dotenv

from openai import BadRequestError
from langchain_openai import ChatOpenAI
from langchain_openai.chat_models.base import OpenAIInvalidRequestError
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import InMemorySaver

# --- конфигурация из .env ---
load_dotenv()

PROJECT_DIR = os.getenv("PROJECT_DIR")
if not PROJECT_DIR:
    raise ValueError("PROJECT_DIR не задан: создайте .env с PROJECT_DIR=/путь/к/проекту")
PROJECT_DIR = os.path.realpath(PROJECT_DIR)

# Составной BASE_URL из HOST и PORT
LLM_HOST = os.getenv("HOST")
LLM_PORT = os.getenv("PORT")
LLM_BASE_URL = f"http://{LLM_HOST}:{LLM_PORT}/v1"

# URL для подзадач (отдельный инстанс на localhost:8081)
SUBTASK_HOST = os.getenv("SUBTASK_HOST", "localhost")
SUBTASK_PORT = os.getenv("SUBTASK_PORT", "8081")
SUBTASK_BASE_URL = f"http://{SUBTASK_HOST}:{SUBTASK_PORT}/v1"

llm = ChatOpenAI(
    base_url=LLM_BASE_URL,
    api_key="none",
    model="local-model",
    temperature=0.2,
)

# LLM для подзадач — экономит токены основной модели
subtask_llm = ChatOpenAI(
    base_url=SUBTASK_BASE_URL,
    api_key="none",
    model="local-model",
    temperature=0.2,
)
checkpointer = InMemorySaver()

# Файлы
LOG_FILE = os.path.join(PROJECT_DIR, "output.md")
INPUT_FILE = os.path.join(PROJECT_DIR, "input.md")
REMARKS_FILE = os.path.join(PROJECT_DIR, "remarks.md")


def _input(prompt: str = "") -> str:
    """Безопасное чтение ввода с обходом проблем кодировки."""
    try:
        sys.stdout.write(prompt)
        sys.stdout.flush()
        return sys.stdin.buffer.readline().decode("utf-8", errors="replace").strip()
    except Exception:
        return input(prompt).strip()


def _log(title: str, content: str) -> None:
    """Записывает блок в лог-файл и выводит в консоль."""
    separator = f"\n{'='*60}\n"
    block = f"{separator} {title}{separator}\n{content}\n{separator}\n"

    # Вывод в консоль
    print(block)

    # Запись в файл
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(block + "\n")


def _safe_path(path: str) -> str:
    """Приводит путь к абсолютному виду."""
    if os.path.isabs(path):
        return os.path.realpath(path)
    abs_path = os.path.realpath(os.path.join(PROJECT_DIR, path))
    return abs_path


# --- инструменты ---
@tool
def list_dir(path: str = ".") -> str:
    """Показывает файлы и папки внутри проекта."""
    try:
        root = _safe_path(path)
        entries = os.listdir(root)
        result = []
        for name in sorted(entries):
            full = os.path.join(root, name)
            prefix = "[dir] " if os.path.isdir(full) else "      "
            result.append(prefix + name)
        return "\n".join(result) if result else "Папка пуста."
    except Exception as e:
        return f"Ошибка: {e}"


@tool
def read_file(path: str) -> str:
    """Читает содержимое файла в проекте."""
    try:
        with open(_safe_path(path), encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return f"Ошибка: файл '{path}' не найден."


@tool
def write_file(path: str, content: str) -> str:
    """Создаёт новый файл или полностью перезаписывает существующий."""
    abs_path = _safe_path(path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    with open(abs_path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"OK: записано {path}"


@tool
def edit_file(path: str, old: str, new: str) -> str:
    """Точечная правка: заменяет фрагмент old на new в существующем файле.

    ВАЖНО: old должен быть УНИКАЛЬНЫМ фрагментом в файле.
    Для надёжности включай 2-3 строки контекста до и после изменения.
    Если файл небольшой (<500 строк) — предпочти write_file.
    """
    try:
        with open(_safe_path(path), encoding="utf-8") as f:
            text = f.read()
    except FileNotFoundError:
        return f"Ошибка: файл '{path}' не найден."

    count = text.count(old)
    if count == 0:
        return f"Ошибка: фрагмент не найден в {path}. Прочитай файл и найди точный текст."
    if count > 1:
        return f"Ошибка: фрагмент встречается {count} раз в {path}. Укажи более длинный уникальный фрагмент (включи контекст)."
    with open(_safe_path(path), "w", encoding="utf-8") as f:
        f.write(text.replace(old, new, 1))
    return f"OK: правка применена к {path}"


@tool
def delete_file(path: str) -> str:
    """Удаляет файл в проекте."""
    try:
        os.remove(_safe_path(path))
        return f"OK: удалён {path}"
    except FileNotFoundError:
        return f"Ошибка: файл '{path}' не найден."


read_tools = [list_dir, read_file]
edit_tools = [list_dir, read_file, write_file, edit_file, delete_file]


def make_system_prompt(goal: str) -> str:
    return (
        f"Проект: {PROJECT_DIR}.\n"
        f"Цель: {goal}\n\n"
        "Две фазы:\n"
        "1. Планирование: изучи проект (list_dir, read_file), опиши решение. Файлы не менять.\n"
        "2. Применение: по подтверждению — edit_file (правка) или write_file (новый файл).\n\n"
        "ФОРМАТ ПЛАНА (этапы и шаги):\n"
        "```plan\n"
        "{\n"
        '  "stages": [\n'
        '    {\n'
        '      "name": "Название этапа",\n'
        '      "steps": [\n'
        '        {"file": "путь", "action": "write", "content": "..."},\n'
        '        {"file": "путь", "action": "edit", "old": "старый текст (уникальный!)", "new": "новый текст"},\n'
        '        {"file": "путь", "action": "delete"}\n'
        "      ]\n"
        "    }\n"
        "  ]\n"
        "}\n"
        "```\n\n"
        "ПРАВИЛА:\n"
        "- Для edit: old должен быть УНИКАЛЬНЫМ (2-3 строки контекста до/после).\n"
        "- Если файл небольшой (<500 строк) — используй write_file целиком.\n"
        "- Каждый шаг должен быть атомарным и самодостаточным.\n"
        "- После плана кратко опиши, что сделано."
    )


planner_agent = None
executor_agent = None
session_num = 1
config = {"configurable": {"thread_id": f"session-{session_num}"}}

# --- память сессии: то, что переносится при перезапуске ---
memory_log = {
    "goal": "",
    "remarks": [],      # все замечания пользователя
    "plans": [],        # последние планы агента
    "edits": [],        # отчёты о внесённых правках
}

SUMMARY_LIMIT = 1500  # максимум символов на один пункт дайджеста


def _clip(text: str, limit: int = SUMMARY_LIMIT) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit] + "… (обрезано)"


def build_digest() -> str:
    """Собирает сжатую сводку сессии для переноса в новый поток."""
    parts = ["КРАТКАЯ СВОДКА ПРЕДЫДУЩЕЙ СЕССИИ (продолжай эту работу):"]
    parts.append(f"Главная цель: {memory_log['goal']}")
    if memory_log["remarks"]:
        parts.append("Замечания пользователя:")
        parts.extend(f"- {r}" for r in memory_log["remarks"])
    if memory_log["plans"]:
        parts.append("Последний предложенный план:")
        parts.append(_clip(memory_log["plans"][-1]))
    if memory_log["edits"]:
        parts.append("Уже внесённые правки (не переделывай их):")
        parts.extend(f"- {_clip(e, 300)}" for e in memory_log["edits"])
    return "\n".join(parts)


class ContextOverflowError(Exception):
    """Контекст модели переполнен."""


def fresh_thread() -> None:
    global session_num, config
    session_num += 1
    config = {"configurable": {"thread_id": f"session-{session_num}"}}
    print(f"Сессия с моделью перезапущена: thread session-{session_num} "
          f"(цель и сводка перенесены).")


def run_agent(agent, user_text: str, system_prompt: str = "") -> str:
    # Формируем полный промт для вывода
    full_prompt = system_prompt + "\n\n--- USER ---\n\n" + user_text if system_prompt else user_text

    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": user_text}]},
            config,
        )
    except (BadRequestError, OpenAIInvalidRequestError) as e:
        if "exceeds the available context" in str(e):
            raise ContextOverflowError(
                "Контекст модели переполнен."
            ) from e
        raise

    # Логирование
    _log("ПРОМПТ К МОДЕЛИ", full_prompt)
    _log("ОТВЕТ МОДЕЛИ", result["messages"][-1].content)

    return result["messages"][-1].content


def run_with_recovery(agent, user_text: str, system_prompt: str = "") -> str:
    """При переполнении: перезапуск сессии с переносом сводки и повтор запроса."""
    try:
        return run_agent(agent, user_text, system_prompt)
    except ContextOverflowError:
        print("\nКонтекст переполнен — перезапускаю сессию, переношу сводку и повторяю запрос...")
        fresh_thread()
        digest = build_digest()
        try:
            return run_agent(agent, f"{digest}\n\n{user_text}", system_prompt)
        except ContextOverflowError:
            raise ContextOverflowError(
                "Контекст переполнен даже после перезапуска. Уменьшите объём задачи "
                "или перезапустите llama-server с большим -c (например, -c 16384)."
            )


def build_task(remarks: list[str]) -> str:
    lines = ["Замечания к цели. Предложи решение:"]
    lines.extend(f"- {r}" for r in remarks)
    return "\n".join(lines)


# --- загрузка/сохранение файлов ---

def load_task_from_file() -> str:
    """Загружает задачу из input.md. Если файл не найден — запрашивает в консоли."""
    if os.path.exists(INPUT_FILE):
        try:
            with open(INPUT_FILE, "r", encoding="utf-8") as f:
                goal = f.read().strip()
            if goal:
                return goal
        except Exception as e:
            print(f"[Внимание] Ошибка чтения {INPUT_FILE}: {e}")

    # Файл не найден или пуст — запрашиваем в консоли
    print(f"Файл {INPUT_FILE} не найден или пуст.")
    while True:
        goal = _input("Введи задачу (или 'exit' — выход): ")
        if goal.lower() in ("exit", "quit"):
            raise SystemExit("Выход.")
        if goal:
            return goal


def load_remarks() -> list[str]:
    """Загружает замечания из remarks.md. Возвращает список строк."""
    if not os.path.exists(REMARKS_FILE):
        return []
    try:
        with open(REMARKS_FILE, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]
        return lines
    except Exception as e:
        print(f"[Внимание] Ошибка чтения {REMARKS_FILE}: {e}")
        return []


def save_remarks(remarks: list[str]) -> None:
    """Сохраняет замечания в remarks.md."""
    os.makedirs(os.path.dirname(REMARKS_FILE), exist_ok=True)
    with open(REMARKS_FILE, "w", encoding="utf-8") as f:
        for r in remarks:
            f.write(r + "\n")


# --- механизм подзадач ---

def _call_subtask_llm(prompt: str) -> str:
    """Отправляет запрос к LLM для подзадач через HTTP API."""
    payload = json.dumps({
        "model": "local-model",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 2048,
    }).encode("utf-8")

    req = urllib.request.Request(
        f"http://{SUBTASK_HOST}:{SUBTASK_PORT}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            result = json.loads(resp.read())
            return result["choices"][0]["message"]["content"]
    except urllib.error.URLError as e:
        return f"[Ошибка подзадачи: не удалось подключиться к {SUBTASK_BASE_URL}: {e}]"


def _parse_plan(plan: str) -> list[dict]:
    """Извлекает план из ответа агента.

    Ожидаемый формат:
    ```plan
    {
      "stages": [
        {
          "name": "Название этапа",
          "steps": [
            {"file": "путь", "action": "write|edit|delete", ...}
          ]
        }
      ]
    }
    ```
    """
    import re
    match = re.search(r"```plan\s*\n(.*?)```", plan, re.DOTALL)
    if not match:
        return []
    try:
        data = json.loads(match.group(1))
        if isinstance(data, dict) and "stages" in data:
            return data["stages"]
    except json.JSONDecodeError:
        pass
    return []


def _format_plan_for_display(stages: list[dict]) -> str:
    """Форматирует план для отображения."""
    lines = []
    for i, stage in enumerate(stages, 1):
        lines.append(f"\n## Этап {i}: {stage['name']}")
        for j, step in enumerate(stage.get("steps", []), 1):
            action = step.get("action", "?").upper()
            file = step.get("file", "?")
            lines.append(f"  {j}. [{action}] {file}")
            if "old" in step:
                lines.append(f"     Старый: {step['old'][:100]}")
            if "new" in step:
                lines.append(f"     Новый: {step['new'][:100]}")
            if "content" in step:
                lines.append(f"     Содержимое: {step['content'][:100]}...")
    return "\n".join(lines)


def _execute_step(step: dict, project_dir: str) -> str:
    """Выполняет один шаг плана."""
    action = step.get("action", "").lower()
    file_path = _safe_path(step.get("file", ""))

    if action == "write":
        content = step.get("content", "")
        try:
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(content)
            return f"[OK] Записано: {step.get('file', '?')}"
        except Exception as e:
            return f"[Ошибка] Запись {step.get('file', '?')}: {e}"

    elif action == "edit":
        try:
            with open(file_path, encoding="utf-8") as f:
                text = f.read()
        except FileNotFoundError:
            return f"[Ошибка] Файл не найден: {step.get('file', '?')}"

        old = step.get("old", "")
        new = step.get("new", "")
        count = text.count(old)
        if count == 0:
            return f"[Ошибка] Фрагмент не найден в {step.get('file', '?')}"
        if count > 1:
            return f"[Ошибка] Фрагмент найден {count} раз в {step.get('file', '?')}"

        text = text.replace(old, new, 1)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(text)
        return f"[OK] Правка применена: {step.get('file', '?')}"

    elif action == "delete":
        try:
            os.remove(file_path)
            return f"[OK] Удалён: {step.get('file', '?')}"
        except FileNotFoundError:
            return f"[Ошибка] Файл не найден: {step.get('file', '?')}"

    else:
        return f"[Ошибка] Неизвестное действие: {action}"


def _execute_plan(stages: list[dict]) -> list[str]:
    """Выполняет все этапы и шаги плана.

    Возвращает список результатов выполнения.
    """
    if not stages:
        return []

    results = []
    print(f"\n>>> Запуск плана ({len(stages)} этапов)...")

    for i, stage in enumerate(stages, 1):
        stage_name = stage.get("name", f"Этап {i}")
        steps = stage.get("steps", [])
        print(f"\n  Этап {i}: {stage_name} ({len(steps)} шагов)")

        for j, step in enumerate(steps, 1):
            desc = f"{step.get('action', '?')} {step.get('file', '?')}"
            print(f"    Шаг {j}: {desc}")

            result = _execute_step(step, PROJECT_DIR)
            results.append(result)
            print(f"      -> {result}")

    print(f"\n>>> План выполнен ({len(results)}/{len(stages)} этапов).")
    return results


# --- основной цикл ---
print(f"Агент готов. Проект: {PROJECT_DIR}.")
print(f"Лог записывается в: {LOG_FILE}")

# Загружаем задачу из файла
goal = load_task_from_file()
print(f"\n>>> Задача загружена: {goal[:100]}...")

# Загружаем начальные замечания из файла
file_remarks = load_remarks()
if file_remarks:
    print(f"\n>>> Замечания в {REMARKS_FILE} ({len(file_remarks)} шт.):")
    for r in file_remarks:
        print(f"  - {r}")

memory_log["goal"] = goal
memory_log["remarks"] = list(file_remarks)

system_prompt = make_system_prompt(goal)
planner_agent = create_react_agent(llm, read_tools, checkpointer=checkpointer,
                                   prompt=system_prompt)
executor_agent = create_react_agent(llm, edit_tools, checkpointer=checkpointer,
                                    prompt=system_prompt)

print(f"\nЦель зафиксирована: {goal}")

# --- главный цикл: план → выполнение → замечания → план → ... ---
while True:
    # 1. Формируем список замечаний: файл + консоль
    console_remark = _input("\nЗамечание (Enter — показать план, 'exit' — выход): ")
    if console_remark.lower() in ("exit", "quit"):
        print("Завершаем. Пока!")
        raise SystemExit

    all_remarks = list(file_remarks)
    if console_remark:
        all_remarks.append(console_remark)

    # Если нет замечаний — показываем план и выходим
    if not all_remarks:
        task = f"Главная цель: {memory_log['goal']}. Предложи решение."
        print("\n>>> Агент готовит решение...")
        try:
            plan = run_with_recovery(planner_agent, task, system_prompt)
        except ContextOverflowError as e:
            print(f"\n[Остановлено] {e}")
            continue
        memory_log["plans"].append(plan)

        stages = _parse_plan(plan)
        if stages:
            print("\n===== СТРУКТУРИРОВАННЫЙ ПЛАН =====")
            print(_format_plan_for_display(stages))
            print("==================================")

        print("\n>>> Применяю план...")
        try:
            results = _execute_plan(stages)
        except Exception as e:
            print(f"\n[Ошибка выполнения плана] {e}")
            results = []

        if results:
            print("\n===== РЕЗУЛЬТАТЫ ВЫПОЛНЕНИЯ =====")
            for i, r in enumerate(results, 1):
                print(f"  {i}. {r}")
            print("=================================")

        print("\n✓ Сессия завершена. Замечаний нет.")
        break

    # Есть замечания — строим задачу и показываем план
    memory_log["remarks"] = all_remarks
    task = build_task(all_remarks)
    print("\n>>> Агент готовит решение...")
    try:
        plan = run_with_recovery(planner_agent, task, system_prompt)
    except ContextOverflowError as e:
        print(f"\n[Остановлено] {e}")
        continue
    memory_log["plans"].append(plan)

    stages = _parse_plan(plan)
    if stages:
        print("\n===== СТРУКТУРИРОВАННЫЙ ПЛАН =====")
        print(_format_plan_for_display(stages))
        print("==================================")

    print("\n>>> Применяю план...")
    try:
        results = _execute_plan(stages)
    except Exception as e:
        print(f"\n[Ошибка выполнения плана] {e}")
        results = []

    if results:
        print("\n===== РЕЗУЛЬТАТЫ ВЫПОЛНЕНИЯ =====")
        for i, r in enumerate(results, 1):
            print(f"  {i}. {r}")
        print("=================================")

    # 2. Спрашиваем о новых замечаниях
    new_remark = _input("\nЕсть ли замечания? (Enter — нет, завершить; текст — замечание, 'reset' — новая цель): ")

    if new_remark.lower() == "reset":
        while True:
            goal = _input("\nЧто сделать? (новая главная цель, 'exit' — выход): ")
            if goal.lower() in ("exit", "quit"):
                print("Завершаем. Пока!")
                raise SystemExit
            if goal:
                break
            print("Нужно описать задачу.")

        memory_log = {"goal": goal, "remarks": [], "plans": [], "edits": []}
        file_remarks = []
        save_remarks([])
        fresh_thread()

        system_prompt = make_system_prompt(goal)
        planner_agent = create_react_agent(llm, read_tools, checkpointer=checkpointer,
                                           prompt=system_prompt)
        executor_agent = create_react_agent(llm, edit_tools, checkpointer=checkpointer,
                                            prompt=system_prompt)
        print(f"\nНовая цель зафиксирована: {goal}")
        continue

    if new_remark:
        # Новое замечание — добавляем в файл
        file_remarks.append(new_remark)
        save_remarks(file_remarks)
        print(f"\n>>> Замечание сохранено в {REMARKS_FILE}. Всего: {len(file_remarks)}")
        continue

    # Enter — сессия завершена
    print("\n✓ Сессия завершена. Замечаний нет.")
    break
