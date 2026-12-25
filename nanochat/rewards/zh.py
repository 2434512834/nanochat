"""Private, dataset-supplied Chinese rubrics. No model or tool execution."""


def components(task, rubric, text):
    if task in ("requirements", "writing"):
        from data.zh_skills.professional import score
    elif task == "dialogue":
        from data.zh_skills.interaction import score
    elif task == "translation":
        from data.zh_skills.translation import score
    elif task in ("knowledge", "search", "citation"):
        from data.zh_skills.retrieval import score
    elif task in ("deep_reasoning", "adaptive", "analysis"):
        from data.zh_skills.deliberation import score
    else:
        raise ValueError(f"Unknown rubric task {task}")
    values = score(rubric, text)
    if ("reward" not in values or any(not isinstance(k, str) or type(v) not in (float, int, bool)
                                        or not 0 <= v <= 1 for k, v in values.items())):
        raise ValueError("Expected finite rubric components in [0,1]")
    return {k: float(v) for k, v in values.items()}


def requires_review(row):
    """Check both branches before trusting a preference or a closed reference."""
    task, rubric = row["task"], row["rubric"]
    answer = row["messages"][-1]["content"]
    chosen = components(task, rubric, answer)
    if chosen["reward"] != 1 or components(task, rubric, row["rejected"])["reward"] >= 1:
        raise ValueError(f"Invalid reference or preference for {task}/{row['skill']}")
    return bool(chosen.get("review_required", 0))


def closed_reward(response, environment):
    if set(environment) != {"task", "rubric"}:
        raise ValueError("Expected task and rubric")
    values = components(environment["task"], environment["rubric"], response)
    if values.get("review_required"):
        raise ValueError("Open-ended review is not a closed RLVR success")
    return values["reward"]
