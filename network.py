"""Nöronları birbirine bağlayan ağ.

Kural neuron.py ile aynı: verilmeyen özellik yok sayılır.

  groups verilmezse            : yalnızca giriş -> E, nöronlar birbirinden habersiz
  groups, grup başına 1 nöron  : Diehl & Cook (herkes kendisi dışında herkesi bastırır)
  groups, grup başına çok nöron: A-WTA (gruplar birbirini bastırır, w_rec verilirse
                                 grup üyeleri birbirini destekler)

Dosya okumaz, yalnızca dizileri alır.

Ağ adım 1: bağlantılar ve run.
Ağ adım 3: open ile art arda görüntü verme, spike_io ile hızlı okuma.
"""
import os
import shutil
import tempfile

import numpy as np

from lava.magma.core.run_conditions import RunSteps
from lava.magma.core.run_configs import Loihi1SimCfg
from lava.proc.dense.process import Dense
from lava.proc.monitor.process import Monitor

from neuron import ConductanceLIF
from spike_io import SpikePlayer, SpikeRecorder, shared_table

_decay = ConductanceLIF.decay
DT = 0.5   # ms

# A-WTA ve Diehl & Cook'un nöron ayarları (awta_brian2_test.py ile aynı).
# Eşik burada yok, çünkü her E nöronunun eşiği farklı.
EXC = dict(dt=DT, v_rest=-65.0, v_reset=-65.0, e_exc=0.0, e_inh=-100.0,
           dv=_decay(tau=100, dt=DT, method="exact"),
           dge=_decay(tau=1, dt=DT, method="euler"),
           dgi=_decay(tau=2, dt=DT, method="euler"),
           refractory=5.0, min_interval=50.0)
INH = dict(dt=DT, v_rest=-60.0, v_reset=-45.0, vth=-40.0, e_exc=0.0, e_inh=-85.0,
           dv=_decay(tau=10, dt=DT, method="exact"),
           dge=_decay(tau=1, dt=DT, method="euler"),
           refractory=2.0)


class WTANetwork:
    """Giriş -> E <-> I ağı.

    weights   : (giriş sayısı, E sayısı), kimden kime. Dosyadaki W ile aynı yön.
    vth       : E eşikleri (mV), tek sayı ya da nöron başına liste.
    groups    : her E nöronunun grup numarası, liste. Verilmezse rekabet yok.
    w_rec     : grup içi destek. Verilmezse 0.
    w_exc_inh : her E'den kendi I nöronuna ağırlık.
    w_inh_exc : I'den başka gruplardaki E'lere bastırma ağırlığı (artı).
    exc, inh  : nöron ayarlarından değiştirilecek olanlar, örneğin
                exc=dict(refractory=3.0).
    """

    def __init__(self, weights, vth, groups=None, w_rec=0.0, w_exc_inh=10.4,
                 w_inh_exc=17.0, exc=None, inh=None):
        self.weights = np.asarray(weights, dtype=float)
        if self.weights.ndim != 2:
            raise ValueError("weights: (giriş, E) boyutunda iki boyutlu dizi olmalı.")
        self.n_in, self.n_exc = self.weights.shape

        self.groups = None if groups is None else np.asarray(groups)
        if self.groups is not None and self.groups.shape != (self.n_exc,):
            raise ValueError(
                f"groups: ağırlıklarda {self.n_exc} E nöronu var, "
                f"{self.groups.size} grup numarası geldi.")
        if min(self.weights.min(), w_rec, w_exc_inh, w_inh_exc) < 0:
            raise ValueError("Ağırlıklar eksi olamaz: bastırmanın yönünü e_inh belirler.")
        if self.groups is None and w_rec > 0:
            raise ValueError("w_rec için groups da verilmeli.")

        self.w_rec, self.w_exc_inh, self.w_inh_exc = w_rec, w_exc_inh, w_inh_exc
        self.vth = vth
        self.exc_params = {**EXC, **(exc or {})}
        self.inh_params = {**INH, **(inh or {})}

    # ---- Kim kime bağlı? Bağlantı düzeni değişecekse yalnızca burası değişir ----

    def exc_inh_matrix(self):
        """E -> I: her E yalnızca kendi I nöronuna."""
        return self.w_exc_inh * np.eye(self.n_exc)

    def inh_exc_matrix(self):
        """I -> E: her I, kendi grubu dışındaki bütün E'lere."""
        return self.w_inh_exc * (self.groups[:, None] != self.groups[None, :])

    def exc_exc_matrix(self):
        """E -> E: grup üyeleri birbirine, kendisi hariç."""
        same = self.groups[:, None] == self.groups[None, :]
        return self.w_rec * (same & ~np.eye(self.n_exc, dtype=bool))

    # ---- Çalıştırma ----

    def run(self, spikes, record_v=False):
        """Tek seferlik: ağı kurar, spikes'ı baştan sona verir, kapatır.

        spikes   : (giriş sayısı, adım) boyutunda 0/1 dizisi (bkz. inputs.py)
        record_v : True ise E zarları da kaydedilir. Yavaştır, küçük ağlar için.

        Dönen sözlük: exc ve inh (nöron, adım) boyutunda spike'lar, istenirse
        v (nöron, adım). Her çağrı dinlenmeden başlar, önceki çağrıyı hatırlamaz.

        Ağ adım 1: eklendi.
        Ağ adım 3: içi open'a taşındı, kullanımı değişmedi.
        """
        spikes = self._check_spikes(spikes)
        with Session(self, spikes.shape[1], record_v) as session:
            return session.present(spikes)

    def open(self, steps):
        """Ağı açık tutar, görüntüler art arda verilir:

            with ag.open(steps=999) as oturum:
                s1 = oturum.present(goruntu1)
                s2 = oturum.present(goruntu2)   # ağ kaldığı yerden devam eder

        steps : her sunumun adım sayısı (görüntü + aradaki boşluk)

        Ağ adım 3: eklendi. Brian2'deki gibi ağ sunumlar arasında sıfırlanmaz.
        Zar kaydı (record_v) burada yok: Lava'nın Monitor'ü okunduktan sonra ağ
        yeniden çalıştırılınca takılıyor. Zar gerekirse run kullanılır.
        """
        return Session(self, steps)

    def _check_spikes(self, spikes, steps=None):
        spikes = np.asarray(spikes)
        if (spikes.ndim != 2 or spikes.shape[0] != self.n_in
                or (steps is not None and spikes.shape[1] != steps)):
            raise ValueError(f"spikes: ({self.n_in}, {steps or 'adım'}) boyutunda "
                             f"olmalı, {spikes.shape} geldi.")
        if not np.isin(spikes, (0, 1)).all():
            raise ValueError("spikes: yalnızca 0 ve 1 içermeli.")
        return spikes

    @staticmethod
    def _connect(out_port, matrix, in_port):
        """Lava'nın Dense bağlantısı. matrix: (hedef, kaynak) boyutunda."""
        dense = Dense(weights=matrix)
        out_port.connect(dense.s_in)
        dense.a_out.connect(in_port)


class Session:
    """Çalışır durumda bir ağ. WTANetwork.open ile yaratılır.

    Ağ adım 3: eklendi. Ağın kurulması WTANetwork.run'dan buraya taşındı.
    record_v yalnızca tek sunumluk run içindir.
    """

    def __init__(self, net, steps, record_v=False):
        self.net, self.steps, n = net, steps, net.n_exc
        self.monitor = self.inh_table = None
        self.is_open = True
        self.folder = tempfile.mkdtemp(prefix="wta_")

        self.in_table, path = self._table("in", net.n_in)
        player = SpikePlayer(path, steps, net.n_in)
        self.exc = exc = ConductanceLIF(shape=(n,), vth=net.vth, verbose=False,
                                        **net.exc_params)
        net._connect(player.s_out, net.weights.T, exc.ge_in)
        self.exc_table = self._record("exc", exc)

        if net.groups is not None:
            inh = ConductanceLIF(shape=(n,), verbose=False, **net.inh_params)
            net._connect(exc.s_out, net.exc_inh_matrix(), inh.ge_in)
            net._connect(inh.s_out, net.inh_exc_matrix(), exc.gi_in)
            self.inh_table = self._record("inh", inh)
            if net.w_rec > 0:
                net._connect(exc.s_out, net.exc_exc_matrix(), exc.ge_in)

        if record_v:
            self.monitor = Monitor()
            self.monitor.probe(exc.v, steps)

    def _table(self, name, n):
        path = os.path.join(self.folder, name + ".bin")
        return shared_table(path, self.steps, n), path

    def _record(self, name, neurons):
        table, path = self._table(name, self.net.n_exc)
        neurons.s_out.connect(SpikeRecorder(path, self.steps, self.net.n_exc).a_in)
        return table

    def present(self, spikes):
        """Bir görüntü sunar. Ağ önceki sunumun bittiği durumdan devam eder."""
        if not self.is_open:
            raise RuntimeError("Oturum kapalı, ag.open ile yenisini açın.")
        self.in_table[:] = self.net._check_spikes(spikes, self.steps).T
        self.exc.run(condition=RunSteps(num_steps=self.steps),
                     run_cfg=Loihi1SimCfg(select_tag="floating_pt"))
        n = self.net.n_exc
        result = {"exc": self.exc_table.T.astype(bool),
                  "inh": np.zeros((n, self.steps), dtype=bool)
                  if self.inh_table is None else self.inh_table.T.astype(bool)}
        if self.monitor is not None:
            v = self.monitor.get_data()[self.exc.name][self.exc.v.name]
            result["v"] = v.reshape(self.steps, n).T
        return result

    def close(self):
        """Lava süreçlerini kapatır, ortak dosyaları siler."""
        if self.is_open:
            self.is_open = False
            self.exc.stop()
            self.in_table = self.exc_table = self.inh_table = None
            shutil.rmtree(self.folder, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()
