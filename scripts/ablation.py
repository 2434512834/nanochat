"""Compare named pretraining variants with a matched baseline."""

from scripts.scaling_law import main

if __name__ == "__main__":
    main(ablation=True)
