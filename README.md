
# Установка
Наиболее простой вариант установить llama в Linux - через пакетный менеджер.
```bash
sudo snap install llama
```

```bash
sudo apt install llama.cpp-tools
```
Итог, llama работает (возможно, не самая свежая версия) но использует CPU

# Запуск LLM сервера

## Сборка llama
Сборка llama под использование GPU и CUDA оправдалась - задачи стали выполняться в разы быстрее. 
```bash
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build --config Release -j
```

------------------------------------------------------------------------------------

## Запуск llama сервера 

### Вариант 1 (7 млрд. параметров)
> Модель: Qwen2.5-7B-Instruct-Q4_K_M.gguf
```bash
./llama-server -m /home/danil/Programming/llm/llama.cpp/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf --host 0.0.0.0 --port 8080 -ngl 99 -c 5000 
```



### Вариант 2 (24 млрд. параметров)
> Модель: Qwen4-HOPE-P62.5-4.0BPW.gguf
```bash
./llama-server -m /home/danil/Programming/llm/llama.cpp/models/Qwen4-HOPE-P62.5-4.0BPW.gguf --ple /home/danil/Programming/llm/llama.cpp/models/Qwen4-35B-A3B-engram-Q8_0.gguf_file -ngl 0  --host 0.0.0.0 --port 8080 -c 500
```
Итог: не хватило мощностей... Особенно RAM. В дополнение: возникли проблемы с драйверами...   --- не хватает выч. мощностей. 



### Вариант 3
> Модель: qwen2.5-coder-14b-instruct-q4_k_m.gguf

```bash
./llama-server -m /home/danil/Programming/llm/llama.cpp/models/qwen2.5-coder-14b-instruct-q4_k_m.gguf -ngl 22 --host 0.0.0.0 --port 8080 -c 5000 

-n 4000
```
Итог: Модель работает, но не способна изменять файлы.




### Вариант 4
> Модель: Qwen3-14B-sk-it.Q4_K_M.gguf
```bash
./llama-server -m /home/danil/Programming/llm/llama.cpp/models/Qwen3-14B-sk-it.Q4_K_M.gguf -ngl 16 --host 0.0.0.0 --port 8080 -c 4096 --grammar-file ru_en.gbnf  
```
Итог: модель способна менять файлы, но работает на словацком языке



### Вариант 5
> Модель: Qwen3-14B-Claude-4.5-Opus-Distill.q4_k_m.gguf
```bash
./llama-server -m /home/danil/Programming/llm/llama.cpp/models/Qwen3-14B-Claude-4.5-Opus-Distill.q4_k_m.gguf --host 0.0.0.0 --port 8080 -ngl 10 -c 4096
```
#### второй агент для подзадач
```bash
./llama-server -m /home/danil/Programming/llm/llama.cpp/models/Qwen3-14B-Claude-4.5-Opus-Distill.q4_k_m.gguf --host 0.0.0.0 --port 8081 -ngl 5 -c 2000 
```
Итог: желаемый результат не достигнут. 


### Вариант 6
> Модель: mistral-nemo-2407-12b-thinking-claude-gemini-gpt5.2-uncensored-heretic-q4_k_m.gguf

```bash
./llama-server -m /home/danil/Programming/llm/llama.cpp/models/mistral-nemo-2407-12b-thinking-claude-gemini-gpt5.2-uncensored-heretic-q4_k_m.gguf --host 0.0.0.0 --port 8080 -ngl 15 -c 4096
```
> Для подзадач

```bash
./llama-server -m /home/danil/Programming/llm/llama.cpp/models/mistral-nemo-2407-12b-thinking-claude-gemini-gpt5.2-uncensored-heretic-q4_k_m.gguf --host 0.0.0.0 --port 8081 -ngl 5 -c 2000 
```

Итог: вместо ответа и конкретных действий, модель возвращает какой-то случайный текст не в контексте задачи. Возможно, модель не правильно понимает задачу.


### Вариант 7

> Модель: gpt-oss-20b-ru-abliterated-Q4_K_M.gguf

```bash
./llama-server -m /home/danil/Programming/llm/llama.cpp/models/gpt-oss-20b-ru-abliterated-Q4_K_M.gguf --host 0.0.0.0 --port 8080 -ngl 2 -c 3000
```

> Для подзадач
```bash
./llama-server -m /home/danil/Programming/llm/llama.cpp/models/gpt-oss-20b-ru-abliterated-Q4_K_M.gguf --host 0.0.0.0 --port 8081 -ngl 1 -c 1000
```
Итог: Не хватает мощности.



### Вариант 8
> Модель: Almora1-14B.Q4_K_M.gguf

#### Запуск сервера
```bash
./llama-server -m /home/danil/Programming/llm/llama.cpp/models/Almora1-14B.Q4_K_M.gguf --host 0.0.0.0 --port 8080 -ngl 15 -c 4096 -b 128 -np 2
```

#### Вывод
> Модель успешно меняет файлы, выполняет подзадачи (в рамках первого же сервера.Т.е. Запускать второй сервер не нужно).
> Ключ -b 128 значительно ускорил работу. 
> Модель эффективно расходует токены. На решение данной задачи потребовалось 923 токена. 




#### Ключи
- `--gpu-layers 1` / `--ngl 20` — сколько слоёв модели держать в VRAM (остальное на CPU).
- `--grammar-file` / `--grammar` — жёсткое ограничение формата вывода (замедляет, не улучшает качество).
- `--cpu-moe`, `--moe-cache-mib`, `--moe-cache-cpu-share` — настройки для MoE‑моделей (для обычной 14B не нужны).
- `--lazy-mode on` — ленивая загрузка тензоров (полезно только для очень больших моделей).
- `-c 24576` — лимит контекста в токенах.
- `-b 128` / `-ub 128` — размер батча (скорость обработки промпта).
- `-np 1` — один параллельный запрос.
- `--load-mode mmap` — модель подгружается с диска по мере надобности (помогает, если не влезает в RAM).


# Развёртывание

```bash
cp .env.example .env
```

```bash
source .venv/bin/activate
```

```bash
uv sync
```

# Запуск ИИ-агента 

```bash
uv run python3 src/llm/agent_v4.py
```


# Проверить результат
```bash
python3 src/skill_hub_1/currate.py
```



# Вопросы 
1. Нужно ли компилировать llama.cpp под конкретную модель? 
2. Где лучше хранить модели? 
3. Что означают маркировки у файлов, как их отличать? 


# Выводы 
1. Использование CPU (intel Core i5) против GPU (Navidia 1660 Super) драмматически снижает скорость 


# Дальнейшие шаги
1. Разработать суб-агентов
2. Оптимизировать контекст
3. Снизить количество согласований с пользователем. Увеличение автономности. 
4. 