from runner import train

for d in (2, 4, 6, 8, 12):
    train("d" + str(d), source="random", depth=d, arm="exact", save=d == 4)
