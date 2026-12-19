"""Train on verified action/observation episodes using the RLVR optimizer."""

import sys


def main():
    from scripts.stage_train import main as train

    sys.argv[1:1] = ["--require-agent-steps", "--verifier=mixed"]
    train("rlvr")


if __name__ == "__main__":
    main()
