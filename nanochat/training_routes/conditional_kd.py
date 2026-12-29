"""Teacher-only context and per-task routing for native distillation."""

from .admission import distill_messages, required_text
from .agent_examples import StageExample, digest
from .encoding import encode_row


def configure(args, parser):
    if args.on_policy_fraction is None:
        args.on_policy_fraction = 1. if args.self_distill else 0.
    if args.soft_weight is None:
        args.soft_weight = 1. if args.self_distill or args.cross_tokenizer else .5
    if args.kd_loss is None:
        args.kd_loss = "reverse" if args.self_distill else "forward"
    if args.self_distill:
        if (args.teacher_dir is not None or args.teacher_step is not None or args.extra_teacher
                or args.cross_tokenizer or args.teacher_route):
            parser.error("Self-distillation uses only the frozen source as teacher")
        args.teacher_dir, args.teacher_step = args.source_dir, args.source_step
        args.kd_active_only = True
    if args.cross_tokenizer:
        if (not args.teacher_dir or args.on_policy_fraction or args.extra_teacher or args.teacher_route
                or args.soft_weight != 1 or args.kd_loss == "topk"):
            parser.error("Cross-tokenizer KD requires one offline teacher, forward/reverse KL and soft-weight 1")
        args.kd_active_only = True
    if args.teacher_route:
        if not args.extra_teacher:
            parser.error("Routing requires --extra-teacher")
        routes = {}
        for task, index in args.teacher_route:
            if (not task.strip() or not index.isascii() or not index.isdecimal()
                    or int(index) > len(args.extra_teacher) or int(index) in routes.setdefault(task, [])):
                parser.error("Invalid or duplicate --teacher-route TASK INDEX")
            routes[task].append(int(index))
        args.teacher_route = routes


def _teacher_prompt(row, messages, method):
    question = messages[-2]
    if question["role"] != "user":
        raise ValueError("Self-distillation requires a final user question")
    original = required_text(question["content"], "question")
    if method == "sdpo":
        failed = required_text(row.get("failed_response"), "failed_response")
        feedback = required_text(row.get("feedback"), "feedback")
        if failed.strip() == messages[-1]["content"].strip():
            raise ValueError("The correction must differ from the failed response")
        hint = f"上次回答：{failed}\n纠错反馈：{feedback}\n请根据反馈重新回答原问题。"
    else:
        demonstration = required_text(row.get("demonstration", messages[-1]["content"]), "demonstration")
        hint = f"参考示范：{demonstration}\n请参考示范回答原问题。"
    return [*messages[:-2], dict(question, content=f"{original}\n\n{hint}"), messages[-1]]


def encode_conditional(row, tokenizer, limit, args, split, *, validation=False):
    """Keep hints out of student tokens and loss, including for disk-backed datasets."""
    if "agent_metadata" in row:
        raise ValueError("Conditioned KD requires text responses")
    (ids, labels), = next(encode_row(row, "distill", tokenizer, limit, validation=validation))
    info = {}
    if args.teacher_route:
        task = required_text(row.get("task", split), "teacher task")
        if task not in args.teacher_route:
            raise ValueError(f"No teacher route for task {task!r}")
        info["teacher_task"] = task
    if args.self_distill:
        messages = distill_messages(row)
        required_text(messages[-1]["content"], "response")
        prefix = tokenizer.render_for_completion({"messages": messages})
        teacher = _teacher_prompt(row, messages, args.self_distill)
        teacher_prefix = tokenizer.render_for_completion({"messages": teacher})
        if ids[:len(prefix)] != prefix or len(teacher_prefix) + len(ids) - len(prefix) > limit:
            raise ValueError("Teacher prompt and full response must fit the context")
        # Only the final answer is shared. Earlier assistant turns remain causal context.
        labels[:len(prefix)-1] = [-100] * (len(prefix)-1)
        info.update(teacher_prefix=teacher_prefix, student_prefix_len=len(prefix))
    info["identity"] = digest(info)
    return [StageExample(((ids, labels),), info)]


def sample_candidates(model, tokenizer, example, limit, rng, args, objective):
    from .sampling import highest_loss
    from scripts.online_pair import sample_reply

    ids, _ = example[0]
    marker = tokenizer.encode_special("<|assistant_start|>")
    start = max(i for i, token in enumerate(ids) if token == marker)
    prefix = list(ids[:start + 1])
    info = getattr(example, "info", {})
    if args.self_distill:
        if len(prefix) != info["student_prefix_len"]:
            raise ValueError("Student prompt boundary changed")
        limit -= max(0, len(info["teacher_prefix"]) - len(prefix))
    candidates = []
    for _ in range(args.student_candidates):
        reply = sample_reply(model, tokenizer, prefix, limit, rng,
                             max_tokens=args.online_max_tokens, attempts=args.online_attempts)
        candidates.append(StageExample(reply, info) if args.self_distill or args.teacher_route else reply)
    if len(candidates) == 1:
        return candidates[0]
    return highest_loss(candidates, objective, label="distillation")
