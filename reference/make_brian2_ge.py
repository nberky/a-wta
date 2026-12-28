"""Adım 5 için Brian2 referansını üretir: tek E nöronu, yalnızca ge girişi.

Testleri çalıştırmak için gerekmez, sonuç brian2_ge.npz içinde duruyor.
Yeniden üretmek için: python make_brian2_ge.py   (Brian2 gerekir)

Denklemler, sabitler ve işlem sırası awta_brian2_test.py ile aynıdır.
"""
import os

import numpy as np
from brian2 import *

prefs.codegen.target = "numpy"
defaultclock.dt = 0.5 * ms
ADIM, AGIRLIK = 800, 0.8

# Rastgele ama sabit giriş: 10. adımdan sonra her adımda %35 olasılıkla spike
giris = np.random.default_rng(5).random(ADIM) < 0.35
giris[:10] = False

E = NeuronGroup(1, """
dv/dt = ((-65*mV - v) + ge * (0*mV - v)) / (100*ms) : volt (unless refractory)
ge : 1
dtimer/dt = 1 : second
""", method="exponential_euler", refractory=5.5 * ms,
    threshold="v > -50*mV and timer > 50*ms", reset="v = -65*mV; timer = 0*ms")
E.v = -65 * mV
E.timer = 100 * ms
E.run_regularly("ge = ge * 0.5", dt=0.5 * ms, when="groups", order=1)

adimlar = np.flatnonzero(giris)
kaynak = SpikeGeneratorGroup(1, np.zeros(len(adimlar), int), adimlar * 0.5 * ms)
baglanti = Synapses(kaynak, E, on_pre=f"ge_post += {AGIRLIK}")
baglanti.connect()

izle = StateMonitor(E, ["v", "ge"], record=0, when="end")
spike = SpikeMonitor(E)
# ge'nin azaldıktan sonraki, yeni spike eklenmeden önceki değeri (Lava'daki kayıt anı)
izle_ge = StateMonitor(E, "ge", record=0, when="thresholds")
run(ADIM * 0.5 * ms)

np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), "brian2_ge.npz"),
         giris=giris.astype(float), agirlik=AGIRLIK, v=izle.v[0] / mV, ge=izle_ge.ge[0],
         spike=np.rint(spike.t / (0.5 * ms)).astype(int))
print("spike adımları:", np.rint(spike.t / (0.5 * ms)).astype(int).tolist())
