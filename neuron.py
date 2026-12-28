"""A-WTA nöronu: Lava'nın LIF'inden miras alan tek sınıf.

Her nöron Lava'da iki parçadır:
  ConductanceLIF    dış yüz: parametreler ve giriş/çıkış kapıları
  PyConductanceLIF  hesap: her adımda ne yapılacağı

Kural: verilmeyen özellik yok sayılır. Hiçbir yeni parametre verilmezse
nöron saf LIF ile birebir aynı çalışır.

Adım 0.5: iskelet.
Adım 1  : gerçek voltajlar (v_rest, v_reset).
"""
import numpy as np

from lava.magma.core.decorator import implements, requires, tag
from lava.magma.core.model.py.ports import PyOutPort
from lava.magma.core.model.py.type import LavaPyType
from lava.magma.core.process.variable import Var
from lava.magma.core.resources import CPU
from lava.magma.core.sync.protocols.loihi_protocol import LoihiProtocol
from lava.proc.lif.models import AbstractPyLifModelFloat
from lava.proc.lif.process import LIF


class ConductanceLIF(LIF):
    """LIF'in bütün parametreleri (shape, du, dv, vth, ...) ve şunlar:

    v_rest  : zarın sızarak döndüğü dinlenme değeri. Verilmezse 0.
    v_reset : spike'tan sonra zarın aldığı değer. Verilmezse v_rest.
    v       : zarın başlangıç değeri. Verilmezse v_rest.

    Adım 0.5: içi boştu, bütün parametreler LIF'ten geliyordu.
    Adım 1  : v_rest ve v_reset eklendi. Lava'nın LIF'inde ikisi de 0'a sabit.
    """

    def __init__(self, *, shape, v_rest=0.0, v_reset=None, v=None, **kwargs):
        # Adım 1: v_reset unutulursa zar 0'a dönüp sürekli ateşlemesin diye
        # varsayılanı 0 değil v_rest. İkisi de verilmezse 0, yani saf LIF.
        if v_reset is None:
            v_reset = v_rest
        if v is None:
            v = v_rest
        super().__init__(shape=shape, v=v, **kwargs)
        self.v_rest = Var(shape=(1,), init=v_rest)
        self.v_reset = Var(shape=(1,), init=v_reset)


@implements(proc=ConductanceLIF, protocol=LoihiProtocol)
@requires(CPU)
@tag("floating_pt")
class PyConductanceLIF(AbstractPyLifModelFloat):
    s_out: PyOutPort = LavaPyType(PyOutPort.VEC_DENSE, float)
    vth: float = LavaPyType(float, float)
    v_rest: np.ndarray = LavaPyType(np.ndarray, float)
    v_reset: np.ndarray = LavaPyType(np.ndarray, float)

    def run_spk(self):
        """Bir zaman adımı. Sıra burada, ayrıntılar metotlarda.

        Adım 0.5: sıra kuruldu.
        Adım 5, 6: ge_in ve gi_in kapılarını okuyan satırlar eklenecek.
        """
        a_in = self.a_in.recv()
        self.receive_input(a_in)
        active = self.not_refractory()
        self.update_membrane(active)
        self.decay_conductances()
        spikes = self.spiking_activation()
        self.reset_voltage(spikes)
        self.start_timers(spikes)
        self.update_threshold(spikes)
        self.s_out.send(spikes)

    # ---- Çalışan metotlar ----

    def receive_input(self, a_in):
        """Bana ne geldi? Gelen girişi akıma ekler.

        Adım 0.5: saf LIF'in akım hesabı.
        Adım 5, 6: ge ve gi de burada artacak. Akım kısmı değişmeyecek.
        """
        self.u[:] = self.u * (1 - self.du) + a_in

    def update_membrane(self, active):
        """Zarım şimdi kaç? Zar v_rest'e doğru sızar, sonra akım eklenir.

        Adım 0.5: saf LIF, zar 0'a sızıyordu.
        Adım 1  : zar v_rest'e sızıyor. E için -65, I için -60 mV gerekiyor.
        Adım 5, 6: ge ve gi zarı kendi voltajlarına çekecek.
        """
        v_new = (self.v_rest + (self.v - self.v_rest) * (1 - self.dv)
                 + self.u + self.bias_mant)
        self.v[active] = v_new[active]

    def spiking_activation(self):
        """Eşiği geçtim mi? Spike atan nöronları döndürür.

        Adım 0.5: saf LIF, bütün nöronlar için tek eşik.
        Adım 2  : her nöronun kendi eşiği olabilecek.
        Adım 4  : son spike'ı çok yakın olan nöron ateşleyemeyecek.
        """
        return self.v > self.vth

    def reset_voltage(self, spikes):
        """Ateşledim, nereye döneyim? Spike atanın zarı v_reset olur.

        Adım 0.5: saf LIF, zar 0'a dönüyordu.
        Adım 1  : zar v_reset'e dönüyor. I nöronunda reset (-45) ile
                  dinlenme (-60) farklı olduğu için ayrı bir değer gerekti.
        """
        self.v[spikes] = self.v_reset

    # ---- Henüz boş metotlar ----

    def not_refractory(self):
        """Dinlenmede miyim? Zarı güncellenecek nöronları döndürür.

        Adım 0.5: etkisiz, bütün nöronlar aktif.
        Adım 3  : spike'tan sonra E 5 ms, I 2 ms aktif olmayacak.
        """
        return np.ones(self.v.shape, dtype=bool)

    def decay_conductances(self):
        """Önceki girişten ne kaldı?

        Adım 0.5: boş.
        Adım 5, 6: ge ve gi her adımda azalacak.
        """
        pass

    def start_timers(self, spikes):
        """Ne zaman ateşledim?

        Adım 0.5: boş.
        Adım 3, 4: refrakter ve en kısa süre sayaçları başlayacak.
        """
        pass

    def update_threshold(self, spikes):
        """Eşiğim değişmeli mi?

        Adım 0.5: boş. Testte eşik sabit olduğu için boş kalacak.
        İleride : eğitimde theta burada artıp azalacak.
        """
        pass
