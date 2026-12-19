def check_fp8(profile, enabled, parser):
    if enabled and profile and not profile.fp8:
        parser.error(f"{profile.name} does not support the project's FP8 training path")
