"""Helpers for Chinese curriculum tests."""

from nanochat.training_routes.admission import parse_training_row


def read_training_rows(path):
    return [parse_training_row(line) for line in path.read_bytes().splitlines()]


def last_reply(row):
    return row["messages"][-1]["content"]
