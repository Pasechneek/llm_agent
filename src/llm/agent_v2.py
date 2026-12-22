import os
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


def _safe_path(path: str) -> str:
    """Приводит путь к абсолютному виду. При относительных путях приоритет — проект, но выход за его пределы не запрещён."""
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
    """Точечная правка: заменяет фрагмент old на new в существующем файле."""
    try:
        with open(_safe_path(path), encoding="utf-8") as f:
            text = f.read()
    except FileNotFoundError:
        return f"Ошибка: файл '{path}' не найден."
    count = text.count(old)
    if count == 0:
        return f"Ошибка: фрагмент не найден в {path}. Прочитай файл и найди точный текст."
    if count > 1:
        return f"Ошибка: фрагмент встречается {count} раз в {path}. Укажи более длинный уникальный фрагмент."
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
        f"Ты — агент-программист. Папка проекта: {PROJECT_DIR}.\n\n"
        f"ГЛАВНАЯ ЦЕЛЬ СЕССИИ (не меняется, все решения подчинены ей):\n"
        f"{goal}\n\n"
        "Все последующие сообщения пользователя — уточнения и замечания к этой цели, "
        "а не новые задачи. Если замечание противоречит цели — укажи на противоречие.\n\n"
        "Работа идёт в две фазы. "
        "Фаза 1 (планирование): изучи проект через list_dir и read_file, "
        "затем опиши решение по шагам. Изменять файлы в этой фазе запрещено. "
        "Фаза 2 (применение): по команде пользователя внеси правки через edit_file "
        "(предпочтительно) или write_file (только для новых файлов), "
        "кратко перечисли изменённые файлы и что сделано.\n\n"
        "ЭФФЕКТИВНОСТЬ КОНТЕКСТА (4096 токенов):\n"
        "Если задача требует работы с несколькими файлами или сложных изменений, "
        "не используй инструменты напрямую — вместо этого опиши подзадачи в формате:\n"
        "```subtasks\n"
        '[\n  {"id": 1, "description": "описание", "file": "путь", "action": "read|write|edit"},\n  ...\n]\n```\n'
        "Доступные действия: read (прочитать), write (записать), edit (заменить фрагмент old на new). "
        "Для edit обязательно укажи поля \"old\" и \"new\". "
        "Подзадачи выполняются на отдельном инстансе (localhost:8081), "
        "а основная задача ставится на паузу — токены не расходуются."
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


def run_agent(agent, user_text: str) -> str:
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
    for m in result["messages"]:
        name = type(m).__name__
        if name == "AIMessage" and m.tool_calls:
            print(f"  [{name}] ВЫЗОВ: {m.tool_calls}")
        elif name == "ToolMessage":
            print(f"  [{name}] {m.name}: {m.content[:200]}")
        else:
            print(f"  [{name}] {m.content[:150]}")
    return result["messages"][-1].content


def run_with_recovery(agent, user_text: str) -> str:
    """При переполнении: перезапуск сессии с переносом сводки и повтор запроса."""
    try:
        return run_agent(agent, user_text)
    except ContextOverflowError:
        print("\nКонтекст переполнен — перезапускаю сессию, переношу сводку и повторяю запрос...")
        fresh_thread()
        digest = build_digest()
        try:
            return run_agent(agent, f"{digest}\n\n{user_text}")
        except ContextOverflowError:
            raise ContextOverflowError(
                "Контекст переполнен даже после перезапуска. Уменьшите объём задачи "
                "или перезапустите llama-server с большим -c (например, -c 16384)."
            )


def build_task(remarks: list[str]) -> str:
    lines = ["Пользователь дал замечания к главной цели. Предложи решение:"]
    for i, remark in enumerate(remarks, 1):
        lines.append(f"{i}. {remark}")
    return "\n".join(lines)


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


def _parse_subtasks(plan: str) -> list[dict]:
    """Извлекает подзадачи из плана агента.

    Ожидаемый формат в плане:
    ```subtasks
    [
      {"id": 1, "description": "...", "file": "path/to/file", "action": "read|write|edit"},
      ...
    ]
    ```
    """
    import re
    match = re.search(r"```subtasks\s*\n(.*?)```", plan, re.DOTALL)
    if not match:
        return []
    try:
        subtasks = json.loads(match.group(1))
        if isinstance(subtasks, list):
            return subtasks
    except json.JSONDecodeError:
        pass
    return []


def _execute_subtask(subtask: dict, project_dir: str) -> str:
    """Выполняет одну подзадачу локально (чтение/запись файлов)."""
    action = subtask.get("action", "").lower()
    file_path = _safe_path(subtask.get("file", ""))

    if action == "read":
        try:
            with open(file_path, encoding="utf-8") as f:
                return f"[Подзадача {subtask.get('id')}] Содержимое {subtask.get('file', '?')}:\n{f.read()}"
        except FileNotFoundError:
            return f"[Подзадача {subtask.get('id')}] Файл не найден: {subtask.get('file', '?')}"
        except Exception as e:
            return f"[Подзадача {subtask.get('id')}] Ошибка чтения: {e}"

    elif action == "write":
        content = subtask.get("content", "")
        try:
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(content)
            return f"[Подзадача {subtask.get('id')}] OK: записано {subtask.get('file', '?')}"
        except Exception as e:
            return f"[Подзадача {subtask.get('id')}] Ошибка записи: {e}"

    elif action == "edit":
        try:
            with open(file_path, encoding="utf-8") as f:
                text = f.read()
        except FileNotFoundError:
            return f"[Подзадача {subtask.get('id')}] Файл не найден: {subtask.get('file', '?')}"
        old = subtask.get("old", "")
        new = subtask.get("new", "")
        count = text.count(old)
        if count == 0:
            return f"[Подзадача {subtask.get('id')}] Фрагмент не найден в {subtask.get('file', '?')}"
        if count > 1:
            return f"[Подзадача {subtask.get('id')}] Фрагмент найден {count} раз в {subtask.get('file', '?')}"
        text = text.replace(old, new, 1)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(text)
        return f"[Подзадача {subtask.get('id')}] OK: правка применена к {subtask.get('file', '?')}"

    else:
        return f"[Подзадача {subtask.get('id')}] Неизвестное действие: {action}"


def _run_subtasks(plan: str) -> tuple[str, list[str]]:
    """Извлекает подзадачи из плана, выполняет их и возвращает (обновлённый_план, результаты).

    Основной агент на паузе — токены не расходуются.
    """
    subtasks = _parse_subtasks(plan)
    if not subtasks:
        return plan, []

    print(f"\n>>> Обнаружены подзадачи ({len(subtasks)}). Основная задача на паузе.")
    print(f"    Запуск подзадач на {SUBTASK_BASE_URL}...")

    results = []
    for st in subtasks:
        desc = st.get("description", "")
        print(f"    Подзадача {st.get('id')}: {desc}")

        # Формируем промпт для подзадачи
        subtask_prompt = (
            f"Выполните подзадачу. Цель всей сессии: {memory_log['goal']}.\n\n"
            f"Подзадача: {desc}\n"
            f"Файл: {st.get('file', '')}\n"
            f"Действие: {st.get('action', '')}"
        )
        if "old" in st:
            subtask_prompt += f"\nЗаменить: {st['old'][:200]}"
        if "content" in st:
            subtask_prompt += f"\nНовое содержимое: {st['content'][:500]}"

        # Запускаем подзадачу через LLM
        subtask_result = _call_subtask_llm(subtask_prompt)
        results.append(subtask_result)

        # Также выполняем локально для записи файлов
        local_result = _execute_subtask(st, PROJECT_DIR)
        print(f"    -> {local_result}")

    print(f">>> Все подзадачи выполнены ({len(results)}/{len(subtasks)}).")
    return plan, results


# --- основной цикл ---
print(f"Агент готов. Проект: {PROJECT_DIR}.")

while True:
    goal = input("\nЧто сделать? (это главная цель всей сессии, 'exit' — выход): ").strip()
    if goal.lower() in ("exit", "quit"):
        print("Done!")
        raise SystemExit
    if goal:
        break
    print("Нужно описать задачу — без цели агенту нечего строить.")

memory_log["goal"] = goal

planner_agent = create_react_agent(llm, read_tools, checkpointer=checkpointer,
                                   prompt=make_system_prompt(goal))
executor_agent = create_react_agent(llm, edit_tools, checkpointer=checkpointer,
                                    prompt=make_system_prompt(goal))

print(f"\nЦель зафиксирована: {goal}")
print("Enter сразу — план по цели. Замечания по одному, Enter — показать план. 'exit' — выход.")

while True:
    # 1. Сбор замечаний
    remarks = []
    while True:
        user = input("\nЗамечание (Enter — показать план, 'exit' — выход): ").strip()
        if user.lower() in ("exit", "quit"):
            print("Завершаем. Пока!")
            raise SystemExit
        if not user:
            break
        remarks.append(user)
    memory_log["remarks"].extend(remarks)

    # 2. Фаза планирования
    if remarks:
        task = build_task(remarks)
    else:
        task = ("Пользователь дал главную цель в начале сессии и не добавил замечаний. "
                "Предложи решение для главной цели.")
    print("\n>>> Агент готовит решение (на CPU это может занять несколько минут)...")
    try:
        plan = run_with_recovery(planner_agent, task)
    except ContextOverflowError as e:
        print(f"\n[Остановлено] {e}")
        continue
    memory_log["plans"].append(plan)
    print("\n===== Предлагаемое решение =====")
    print(plan)
    print("================================")

    # 2.5. Запуск подзадач (если есть)
    subtask_results = []
    plan, subtask_results = _run_subtasks(plan)
    if subtask_results:
        print("\n===== Результаты подзадач =====")
        for i, r in enumerate(subtask_results, 1):
            print(f"\n--- Подзадача {i} ---")
            print(r[:1000])
        print("=============================")

    # 3. Вопрос «применить?»
    answer = input("\nПрименить? (Enter — да, текст — новое замечание): ").strip()
    if answer:
        remarks.append(answer)
        memory_log["remarks"].append(answer)
        continue

    # 4. Фаза применения
    print("\n>>> Агент вносит правки...")
    executor_prompt = (
        "Пользователь подтвердил план. Применяй его сейчас через edit_file/write_file.\n\n"
        "ПОДТВЕРЖДЁННЫЙ ПЛАН:\n"
        f"{plan}\n\n"
        "Внимательно следуй этому плану. Используй edit_file для правки существующих файлов "
        "и write_file для создания новых."
    )
    if subtask_results:
        executor_prompt += (
            "\n\nУЖЕ ВЫПОЛНЕНО (подзадачи, не повторяй):\n"
            + "\n".join(f"- {r[:500]}" for r in subtask_results)
        )
    try:
        reply = run_with_recovery(executor_agent, executor_prompt)
    except ContextOverflowError as e:
        print(f"\n[Остановлено] {e}")
        continue
    memory_log["edits"].append(reply)
    print(f"\nАгент: {reply}")

    # 5. Вопрос о замечаниях
    extra = input("\nЕсть ли замечания? (Enter — нет, текст — новое замечание, 'reset' — новая цель): ").strip()
    if extra.lower() == "reset":
        while True:
            goal = input("\nЧто сделать? (новая главная цель, 'exit' — выход): ").strip()
            if goal.lower() in ("exit", "quit"):
                print("Завершаем. Пока!")
                raise SystemExit
            if goal:
                break
            print("Нужно описать задачу.")
        memory_log = {"goal": goal, "remarks": [], "plans": [], "edits": []}
        fresh_thread()  # новая цель — и новый поток тоже
        planner_agent = create_react_agent(llm, read_tools, checkpointer=checkpointer,
                                           prompt=make_system_prompt(goal))
        executor_agent = create_react_agent(llm, edit_tools, checkpointer=checkpointer,
                                            prompt=make_system_prompt(goal))
        print(f"\nНовая цель зафиксирована: {goal}")
        continue
    if extra:
        remarks = [extra]
        memory_log["remarks"].append(extra)
        continue
