"""
The ARC dataset from Allen AI.
https://huggingface.co/datasets/allenai/ai2_arc
"""

from tasks.common import Task, load_hub_dataset, render_mc


class ARC(Task):
    def __init__(self, subset, split, **kwargs):
        super().__init__(**kwargs)
        if subset not in {"ARC-Easy", "ARC-Challenge"}:
            raise ValueError("ARC subset must be ARC-Easy or ARC-Challenge")
        if split not in {"train", "validation", "test"}:
            raise ValueError("ARC split must be train|validation|test")
        self.ds = load_hub_dataset("allenai/ai2_arc", subset, split=split).shuffle(seed=42)

    @property
    def eval_type(self):
        return "categorical"

    def num_examples(self):
        return len(self.ds)

    def get_example(self, index):
        row = self.ds[index]
        question = row["question"]  # the question text
        choices = row["choices"]["text"]  # the text of each choice
        answer_string = row["answerKey"]  # e.g. "A", "B", "C", "D"
        letters = row["choices"]["label"]  # e.g. ["A", "B", "C", "D"]
        if answer_string not in letters:
            raise ValueError(f"ARC answer {answer_string!r} must be one of {letters}")
        # create and return the Conversation object
        user_message = render_mc(question, letters, choices)
        messages = [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": answer_string},
        ]
        return {
            "messages": messages,
            "letters": letters,  # useful during evaluation, so we can narrow and clamp the assistant prediction to one of the letters
        }

    def evaluate(self, problem, completion):
        # the assert here is not strictly speaking needed, but currently the way we eval, we expect this to be true
        # I'm going to leave the assert here to prevent footguns, but possibly in the future can remove it.
        if completion not in problem["letters"]:
            return False
        assistant_message = problem["messages"][-1]["content"]  # e.g. "A"
        return completion == assistant_message
