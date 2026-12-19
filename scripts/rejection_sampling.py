"""Generate verified distillation trajectories from labeled prompts."""

from scripts.kd_generate import main

if __name__ == "__main__":
    main(rejection_only=True)
