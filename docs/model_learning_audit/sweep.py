from runner import train

for task in ["digits", "reverse", "case", "retell", "shorten"]:
    try:
        train("detach_" + task, task=task)
    except (KeyError, ValueError, AssertionError) as e:
        print(task, e)
for arm in ["detach", "original"]:
    train(arm + "461", arm=arm, seed=461)
    for n in (1, 8, 32):
        train(arm + "size" + str(n), n, arm)
for arm in ["detach", "original"]:
    for name, kwargs in [
        ("main25", dict(main=0.0001, emb=0.0004, scalars=0.0004)),
        ("main50", dict(main=0.0002, emb=0.0004, scalars=0.0004)),
        ("main200", dict(main=0.0008, emb=0.0004, scalars=0.0004)),
        ("head10", dict(head=0.00004)),
        ("head25", dict(head=0.0001)),
        ("head50", dict(head=0.0002)),
        ("emb25", dict(emb=0.0001)),
        ("emb50", dict(emb=0.0002)),
        ("warm", dict(warmup=32)),
        ("tail", dict(tail=64)),
        ("wd", dict(wd=0)),
        ("clip", dict(clip=None)),
        ("group", dict(main=0.0001)),
    ]:
        train(arm + "_" + name, arm=arm, **kwargs)
