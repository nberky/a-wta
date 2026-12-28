"""Ağ adım 1 için Brian2 referansı: 2 grup x 3 nöronluk oyuncak ağ.

Aynı giriş üç ağa verilir: rekabetsiz, Diehl & Cook ve A-WTA.
Denklemler, sabitler ve bağlantı kuralları awta_brian2_test.py ile aynıdır.
Testleri çalıştırmak için gerekmez, sonuç brian2_toy.npz içinde duruyor.
"""
import os
import sys

import numpy as np
from brian2 import *

BURASI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BURASI, ".."))
from inputs import poisson

prefs.codegen.target = "numpy"
ADIM, N, N_IN = 700, 6, 8
ESIK = -45.0

# İlk 4 giriş 1. grubu, son 4 giriş 2. grubu besler. 1. grubun girişi daha hızlı.
giris = poisson([260] * 4 + [200] * 4, ADIM, 0.5, seed=3)
rng = np.random.default_rng(1)
W = rng.uniform(1.2, 1.8, (N_IN, N))
W[:4, 3:] = 0
W[4:, :3] = 0


def kos(gruplar, w_rec):
    start_scope()
    defaultclock.dt = 0.5 * ms
    E = NeuronGroup(N, """
    dv/dt = ((-65*mV - v) + ge*(0*mV - v) + gi*(-100*mV - v)) / (100*ms) : volt (unless refractory)
    ge : 1
    gi : 1
    dtimer/dt = 1 : second
    grp : integer (constant)
    """, method="exponential_euler", refractory=5.5 * ms,
        threshold="v > %f*mV and timer > 50*ms" % ESIK, reset="v = -65*mV; timer = 0*ms")
    E.v = -65 * mV
    E.timer = 100 * ms
    I = NeuronGroup(N, """
    dv/dt = ((-60*mV - v) + ge*(0*mV - v) + gi*(-85*mV - v)) / (10*ms) : volt (unless refractory)
    ge : 1
    gi : 1
    grp : integer (constant)
    """, method="exponential_euler", refractory=2.5 * ms, threshold="v > -40*mV", reset="v = -45*mV")
    I.v = -60 * mV
    for g in (E, I):
        g.run_regularly("ge = ge * 0.5; gi = gi * 0.75", dt=0.5 * ms, when="groups", order=1)
    kim, ne = np.nonzero(giris)
    X = SpikeGeneratorGroup(N_IN, kim, ne * 0.5 * ms)
    S = Synapses(X, E, "w : 1", on_pre="ge_post += w")
    S.connect()
    S.w = W[S.i[:], S.j[:]]
    net = Network(E, I, X, S)
    if gruplar is not None:
        E.grp = I.grp = gruplar
        ei = Synapses(E, I, on_pre="ge_post += 10.4")
        ei.connect(j="i")
        ie = Synapses(I, E, on_pre="gi_post += 17.0")
        ie.connect("grp_pre != grp_post")
        net.add(ei, ie)
        if w_rec > 0:
            ee = Synapses(E, E, on_pre="ge_post += %f" % w_rec)
            ee.connect("grp_pre == grp_post and i != j")
            net.add(ee)
    v, se, si = StateMonitor(E, "v", record=True, when="end"), SpikeMonitor(E), SpikeMonitor(I)
    net.add(v, se, si)
    net.run(ADIM * 0.5 * ms)

    def tablo(m):
        x = np.zeros((N, ADIM), bool)
        x[m.i[:], np.rint(m.t / (0.5 * ms)).astype(int)] = True
        return x
    return v.v / mV, tablo(se), tablo(si)


kayit = dict(giris=giris, W=W, esik=ESIK, w_rec=1.0)
for ad, gruplar, w_rec in (("sade", None, 0.0), ("diehl", [0, 1, 2, 3, 4, 5], 0.0),
                           ("awta", [0, 0, 0, 1, 1, 1], 1.0)):
    zar, e_tablo, i_tablo = kos(gruplar, w_rec)
    kayit.update({ad + "_v": zar, ad + "_exc": e_tablo, ad + "_inh": i_tablo})
    print(f"{ad:6s} E spike sayıları {e_tablo.sum(1).tolist()} | I {i_tablo.sum(1).tolist()}")
np.savez(os.path.join(BURASI, "brian2_toy.npz"), **kayit)
