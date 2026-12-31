"""Ağa verilecek spike'ları üretir.

Ağ spike'ların nereden geldiğini bilmez, yalnızca (giriş sayısı, adım) boyutunda
0/1 dizisi alır. Yeni bir dağılım denemek için buraya aynı biçimde dizi döndüren
bir fonksiyon eklemek yeterlidir, network.py değişmez.
"""
import numpy as np


def poisson(rates, steps, dt, seed):
    """Her giriş, her adımda hızıyla orantılı bir olasılıkla spike atar.

    rates : giriş başına hız (Hz), liste
    steps : adım sayısı
    dt    : bir adımın süresi (ms)
    seed  : aynı seed aynı spike'ları verir
    """
    p = np.asarray(rates, dtype=float) * dt / 1000
    if p.ndim != 1 or np.any(p < 0) or np.any(p > 1):
        raise ValueError("poisson: rates 0 ile 1000/dt Hz arasında bir liste olmalı.")
    rng = np.random.default_rng(seed)
    return (rng.random((len(p), steps)) < p[:, None]).astype(float)
