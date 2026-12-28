"""Adım 6 için Brian2 referansını üretir: A-WTA'nın E ve I nöronları, ayrı ayrı.

  E nöronu: rastgele ge ve gi girişi birlikte, ağırlık gi için A-WTA'daki 17
  I nöronu: rastgele E spike'ları, ağırlık A-WTA'daki 10.4

Testleri çalıştırmak için gerekmez, sonuç brian2_gi.npz içinde duruyor.
Denklemler, sabitler ve işlem sırası awta_brian2_test.py ile aynıdır.
"""
import os

import numpy as np
from brian2 import *

prefs.codegen.target = "numpy"
defaultclock.dt = 0.5 * ms
ADIM = 1000
rng = np.random.default_rng(6)


def rastgele(olasilik):
    x = rng.random(ADIM) < olasilik
    x[:10] = False
    return x


giris = {"e_ge": rastgele(0.35), "e_gi": rastgele(0.008), "i_ge": rastgele(0.04)}
agirlik = {"e_ge": 4.0, "e_gi": 17.0, "i_ge": 10.4}

E = NeuronGroup(1, """
dv/dt = ((-65*mV - v) + ge*(0*mV - v) + gi*(-100*mV - v)) / (100*ms) : volt (unless refractory)
ge : 1
gi : 1
dtimer/dt = 1 : second
""", method="exponential_euler", refractory=5.5 * ms,
    threshold="v > -27*mV and timer > 50*ms", reset="v = -65*mV; timer = 0*ms")
E.v = -65 * mV
E.timer = 100 * ms

I = NeuronGroup(1, """
dv/dt = ((-60*mV - v) + ge*(0*mV - v) + gi*(-85*mV - v)) / (10*ms) : volt (unless refractory)
ge : 1
gi : 1
""", method="exponential_euler", refractory=2.5 * ms,
    threshold="v > -40*mV", reset="v = -45*mV")
I.v = -60 * mV

for g in (E, I):
    g.run_regularly("ge = ge * 0.5; gi = gi * 0.75", dt=0.5 * ms, when="groups", order=1)


def bagla(ad, hedef, degisken):
    k = np.flatnonzero(giris[ad])
    kaynak = SpikeGeneratorGroup(1, np.zeros(len(k), int), k * 0.5 * ms)
    s = Synapses(kaynak, hedef, on_pre=f"{degisken}_post += {agirlik[ad]}")
    s.connect()
    return kaynak, s


net = Network(E, I)
net.add(*bagla("e_ge", E, "ge"), *bagla("e_gi", E, "gi"), *bagla("i_ge", I, "ge"))
ve, vi = (StateMonitor(g, "v", record=0, when="end") for g in (E, I))
gi = StateMonitor(E, "gi", record=0, when="thresholds")
se, si = SpikeMonitor(E), SpikeMonitor(I)
net.add(ve, vi, gi, se, si)
net.run(ADIM * 0.5 * ms)

adim = lambda m: np.rint(m.t / (0.5 * ms)).astype(int)
np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), "brian2_gi.npz"),
         **{k: x.astype(float) for k, x in giris.items()},
         **{"w_" + k: w for k, w in agirlik.items()},
         v_e=ve.v[0] / mV, gi_e=gi.gi[0], spike_e=adim(se), v_i=vi.v[0] / mV, spike_i=adim(si))
print("E spike:", adim(se).tolist(), "| gi girişi:", np.flatnonzero(giris["e_gi"]).tolist())
print("I spike:", len(si.t), "| I girişi:", int(giris["i_ge"].sum()), "| en düşük E zarı:", (ve.v[0] / mV).min())
