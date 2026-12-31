"""Nöronları birbirine bağlayan ağ.

Kural neuron.py ile aynı: verilmeyen özellik yok sayılır.

  groups verilmezse            : yalnızca giriş -> E, nöronlar birbirinden habersiz
  groups, grup başına 1 nöron  : Diehl & Cook (herkes kendisi dışında herkesi bastırır)
  groups, grup başına çok nöron: A-WTA (gruplar birbirini bastırır, w_rec verilirse
                                 grup üyeleri birbirini destekler)

Dosya okumaz, yalnızca dizileri alır.

Ağ adım 1: bağlantılar ve run.
"""
import numpy as np

from lava.magma.core.run_conditions import RunSteps
from lava.magma.core.run_configs import Loihi1SimCfg
from lava.proc.dense.process import Dense
from lava.proc.io.sink import RingBuffer as Sink
from lava.proc.io.source import RingBuffer as Source
from lava.proc.monitor.process import Monitor

from neuron import ConductanceLIF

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
        """Ağı kurar, spikes'ı baştan sona verir ve sonuçları döndürür.

        spikes   : (giriş sayısı, adım) boyutunda 0/1 dizisi (bkz. inputs.py)
        record_v : True ise E zarları da kaydedilir

        Dönen sözlük: exc ve inh (nöron, adım) boyutunda spike'lar, istenirse
        v (nöron, adım). Her çağrı dinlenmeden başlar, önceki çağrıyı hatırlamaz.
        """
        spikes = np.asarray(spikes, dtype=float)
        if spikes.ndim != 2 or spikes.shape[0] != self.n_in:
            raise ValueError(
                f"spikes: ({self.n_in}, adım) boyutunda olmalı, {spikes.shape} geldi.")
        steps, n = spikes.shape[1], self.n_exc

        source = Source(data=spikes)
        exc = ConductanceLIF(shape=(n,), vth=self.vth, verbose=False, **self.exc_params)
        exc_sink = Sink(shape=(n,), buffer=steps)
        self._connect(source.s_out, self.weights.T, exc.ge_in)
        exc.s_out.connect(exc_sink.a_in)

        inh_sink = None
        if self.groups is not None:
            inh = ConductanceLIF(shape=(n,), verbose=False, **self.inh_params)
            inh_sink = Sink(shape=(n,), buffer=steps)
            self._connect(exc.s_out, self.exc_inh_matrix(), inh.ge_in)
            self._connect(inh.s_out, self.inh_exc_matrix(), exc.gi_in)
            inh.s_out.connect(inh_sink.a_in)
            if self.w_rec > 0:
                self._connect(exc.s_out, self.exc_exc_matrix(), exc.ge_in)

        if record_v:
            monitor = Monitor()
            monitor.probe(exc.v, steps)

        exc.run(condition=RunSteps(num_steps=steps),
                run_cfg=Loihi1SimCfg(select_tag="floating_pt"))
        result = {"exc": exc_sink.data.get() > 0,
                  "inh": np.zeros((n, steps), dtype=bool)
                  if inh_sink is None else inh_sink.data.get() > 0}
        if record_v:
            result["v"] = monitor.get_data()[exc.name][exc.v.name].reshape(steps, n).T
        exc.stop()
        return result

    @staticmethod
    def _connect(out_port, matrix, in_port):
        """Lava'nın Dense bağlantısı. matrix: (hedef, kaynak) boyutunda."""
        dense = Dense(weights=matrix)
        out_port.connect(dense.s_in)
        dense.a_out.connect(in_port)
