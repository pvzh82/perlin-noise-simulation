import time


def prng(seed):
    a = 166455
    c = 1012904223
    m = 2**32
    seed = (a * seed + c) % m
    return seed / m, seed


seed = int(time.time() * 1000)

for _ in range(5):
    numero, seed = prng(seed)
    print(numero)
