"""Serve one rollout worker on a private, trusted shared filesystem."""
import argparse
import time
from nanochat.rollout.service import Worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    worker = Worker(args.queue, args.device)
    worker.queue.mkdir(exist_ok=True, parents=True)
    while True:
        if not worker.poll():
            time.sleep(.05)
        elif args.once:
            break


if __name__ == "__main__":
    main()
