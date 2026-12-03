"""ChatCORE metrics used during supervised fine-tuning."""

from nanochat.common import print0
from chat.engine import Engine
from tasks.chat_eval import (
    BASELINE_ACCURACIES,
    CHATCORE_CATEGORICAL_TASKS,
    CHINESE_GATE_TASKS,
    run_chat_eval,
)


def evaluate_chatcore(model, tokenizer, *, batch_size, max_cat):
    engine = Engine(model, tokenizer)
    all_tasks = CHATCORE_CATEGORICAL_TASKS + CHINESE_GATE_TASKS
    baseline_accuracies = BASELINE_ACCURACIES
    task_results = {}
    for task_name in all_tasks:
        max_problems = None if max_cat < 0 else max_cat  # -1 means no limit
        acc = run_chat_eval(
            task_name,
            model,
            tokenizer,
            engine,
            batch_size=batch_size,
            max_problems=max_problems,
        )
        if isinstance(acc, bool) or not isinstance(acc, (int, float)):
            raise TypeError(f"chat evaluation for {task_name} must return numeric accuracy")
        acc = float(acc)
        task_results[task_name] = acc
        print0(f"  {task_name}: {100 * acc:.2f}%")

    # Compute ChatCORE metrics (mean centered accuracy, ranges from 0=random to 1=perfect)
    def centered_mean(tasks, results, baselines):
        return sum((results[t] - baselines[t]) / (1.0 - baselines[t]) for t in tasks) / len(
            tasks
        )

    chatcore_cat = centered_mean(all_tasks, task_results, baseline_accuracies)
    chinese_gate = centered_mean(CHINESE_GATE_TASKS, task_results, baseline_accuracies)
    return chatcore_cat, chinese_gate, task_results
