"""A-WTA nöronu: Lava'nın LIF'inden miras alan tek sınıf.

Her nöron Lava'da iki parçadır:
  ConductanceLIF    dış yüz: parametreler ve giriş/çıkış kapıları
  PyConductanceLIF  hesap: her adımda ne yapılacağı

Kural: verilmeyen özellik yok sayılır. Hiçbir yeni parametre verilmezse
nöron saf LIF ile birebir aynı çalışır.

Biten adımlar:
  0.5  İskelet: LIF'ten miras, saf LIF ile aynı sonuç.
  1    Gerçek voltajlar: v_rest ve v_reset.
  2    Nöron başına eşik: vth tek sayı ya da liste olabilir.
  3    Refrakter: spike'tan sonra zar refractory ms boyunca donar.
  4    Ateşleme kilidi: iki spike arasında en az min_interval ms geçer.
  5    Uyarıcı iletkenlik ge: gelen spike zarı e_exc voltajına çeker.
  6    Bastırıcı iletkenlik gi: gelen spike zarı e_inh voltajına çeker.

Nöron A-WTA ve Diehl & Cook testleri için tamam. Eğitim için kalan:
update_threshold (theta).

Her metodun açıklamasında hangi adımda, ne için değiştiği yazar.
"""
import numpy as np

from lava.magma.core.decorator import implements, requires, tag
from lava.magma.core.model.py.ports import PyInPort, PyOutPort
from lava.magma.core.model.py.type import LavaPyType
from lava.magma.core.process.ports.ports import InPort
from lava.magma.core.process.variable import Var
from lava.magma.core.resources import CPU
from lava.magma.core.sync.protocols.loihi_protocol import LoihiProtocol
from lava.proc.lif.models import AbstractPyLifModelFloat
from lava.proc.lif.process import LIF


class ConductanceLIF(LIF):
    """LIF'in bütün parametreleri (shape, du, dv, vth, ...) ve şunlar:

    v_rest     : dinlenme voltajı (mV). Verilmezse 0.
    v_reset    : spike'tan sonraki voltaj (mV). Verilmezse v_rest.
    v          : başlangıç voltajı (mV). Verilmezse v_rest.
    vth        : eşik (mV). Tek sayı ya da nöron başına liste. Verilmezse 10.
    refractory : spike'tan sonra zarın donduğu süre (ms). Tek sayı ya da
                 nöron başına liste. Verilmezse 0, yani donma yok.
    min_interval : iki spike arasındaki en kısa süre (ms). Bu sürede zar
                 çalışır ama nöron ateşleyemez. Tek sayı ya da nöron başına
                 liste. Verilmezse 0, yani kilit yok.
    dt         : bir Lava adımının süresi (ms). refractory ya da min_interval
                 verilirse gerekir.
    e_exc      : ge'nin zarı çektiği voltaj (mV). Verilmezse 0.
    dge        : ge'nin her adımda azalan payı, 0 ile 1 arası. Zaman
                 sabitinden hesaplamak için ConductanceLIF.decay kullanılır.
                 Verilmezse 1: spike'ın etkisi tek adım sürer.
    e_inh      : gi'nin zarı çektiği voltaj (mV). Verilmezse v_rest.
    dgi        : gi'nin her adımda azalan payı, dge gibi. Verilmezse 1.
    verbose    : False ise birim bilgisi yazılmaz.

    Adım 0.5: içi boştu, bütün parametreler LIF'ten geliyordu.
    Adım 1  : v_rest ve v_reset eklendi. Lava'nın LIF'inde ikisi de 0'a sabit.
    Adım 2  : vth liste olabiliyor. Eğitilmiş ağda her nöronun eşiği farklı.
    Adım 3  : refractory ve dt eklendi. A-WTA'da E 5 ms, I 2 ms donuyor.
              Birim bilgisi ilk nöron yaratılırken bir kez yazılıyor.
    Adım 4  : min_interval eklendi. A-WTA'da yalnızca E nöronlarında, 50 ms.
    Adım 5  : ge_in kapısı, e_exc, dge ve decay eklendi. ge_in bağlanmazsa ge
              hep 0'dır ve nöron önceki adımdakiyle birebir aynı çalışır.
    Adım 6  : gi_in kapısı, e_inh ve dgi eklendi. A-WTA'da gruplar arası
              rekabet nörona bu kapıdan giriyor.

    Giriş kapıları: a_in (akım, LIF'ten), ge_in (uyarıcı iletkenlik) ve
    gi_in (bastırıcı iletkenlik). ge_in ve gi_in'e gelen ağırlıklar ARTI
    olmalıdır: bastırmanın yönünü ağırlığın işareti değil e_inh belirler.
    """

    _units_shown = False

    def __init__(self, *, shape, v_rest=0.0, v_reset=None, v=None, vth=10.0,
                 refractory=0.0, min_interval=0.0, dt=None,
                 e_exc=0.0, dge=1.0, e_inh=None, dgi=1.0, verbose=True,
                 **kwargs):
        if verbose and not ConductanceLIF._units_shown:
            self.print_units()
            ConductanceLIF._units_shown = True

        # Adım 1: v_reset unutulursa zar 0'a dönüp sürekli ateşlemesin diye
        # varsayılanı 0 değil v_rest. İkisi de verilmezse 0, yani saf LIF.
        if v_reset is None:
            v_reset = v_rest
        if v is None:
            v = v_rest
        super().__init__(shape=shape, v=v, **kwargs)
        self.v_rest = Var(shape=(1,), init=v_rest)
        self.v_reset = Var(shape=(1,), init=v_reset)
        # Adım 2: LIF'te vth bütün nöronlar için tek yerdi, artık nöron başına.
        self.vth = Var(shape=shape, init=self._per_neuron("vth", vth, shape))
        # Adım 3: donma süresi (adım) ve her nöronun kalan donma adımı.
        refractory = self._per_neuron("refractory", refractory, shape)
        self.refractory_steps = Var(
            shape=shape, init=self._ms_to_steps("refractory", refractory, dt))
        self.refractory_left = Var(shape=shape, init=0)
        # Adım 4: kilit süresi (adım) ve kilidin açılmasına kalan adım.
        min_interval = self._per_neuron("min_interval", min_interval, shape)
        self.interval_steps = Var(
            shape=shape,
            init=self._ms_to_steps("min_interval", min_interval, dt))
        self.interval_left = Var(shape=shape, init=0)
        # Adım 5: ikinci giriş kapısı ve uyarıcı iletkenlik.
        self._check_fraction("dge", dge)
        self.ge_in = InPort(shape=shape)
        self.ge = Var(shape=shape, init=0.0)
        self.e_exc = Var(shape=(1,), init=e_exc)
        self.dge = Var(shape=(1,), init=dge)
        # Adım 6: üçüncü giriş kapısı ve bastırıcı iletkenlik. e_inh
        # unutulursa bastırma nöronu uyarmasın diye varsayılanı v_rest.
        self._check_fraction("dgi", dgi)
        self.gi_in = InPort(shape=shape)
        self.gi = Var(shape=shape, init=0.0)
        self.e_inh = Var(shape=(1,), init=v_rest if e_inh is None else e_inh)
        self.dgi = Var(shape=(1,), init=dgi)

    @staticmethod
    def _check_fraction(name, value):
        """Adım 5, 6: azalma payı 0 ile 1 arasında değilse hata verir."""
        if not 0 <= value <= 1:
            raise ValueError(f"{name}: 0 ile 1 arasında olmalı, {value} geldi.")

    @staticmethod
    def decay(tau=None, dt=None, method=None):
        """Zaman sabitini "her adımda azalan pay"a çevirir (du, dv, dge, dgi).

        tau, dt : ms
        method  : "euler" -> dt / tau             (basit yaklaşım)
                  "exact" -> 1 - exp(-dt / tau)   (tam çözüm)

        Adım 5: yalnızca nöron kurulurken bir kez çalışır, Lava'ya tek bir
        sayı gider. Yöntemin varsayılanı bilerek yok: dt tau'ya yakınsa iki
        sonuç belirgin farklıdır ve ağ hangisiyle eğitildiyse o seçilmelidir.
        """
        if tau is None or dt is None or tau <= 0 or dt <= 0:
            raise ValueError("decay: tau ve dt (ms) verilmeli ve 0'dan büyük olmalı.")
        if method == "exact":
            return 1 - np.exp(-dt / tau)
        if method == "euler":
            if dt > tau:
                raise ValueError(
                    f"decay: euler için dt ({dt}) tau'dan ({tau}) büyük olamaz.")
            return dt / tau
        raise ValueError('decay: method "euler" ya da "exact" olmalı.')

    @staticmethod
    def print_units():
        """Parametrelerin birimlerini yazar. İstendiğinde elle de çağrılabilir."""
        print("ConductanceLIF birimleri (bir kez yazılır, verbose=False ile kapanır)\n"
              "  v_rest, v_reset, v : mV, ondalıklı tek sayı\n"
              "  vth                : mV, ondalıklı tek sayı ya da nöron başına liste\n"
              "  refractory         : ms, ondalıklı tek sayı ya da nöron başına liste\n"
              "  min_interval       : ms, ondalıklı tek sayı ya da nöron başına liste\n"
              "  dt                 : ms, bir Lava adımının süresi\n"
              "                       (refractory ve min_interval için gerekli)\n"
              "  du, dv             : birimsiz, her adımda sızan oran (0 ile 1 arası)\n"
              "  a_in               : mV, gelen girişin zara eklediği miktar\n"
              "  ge_in, gi_in       : birimsiz, sızıntıya oranla iletkenlik, hep artı\n"
              "  e_exc, e_inh       : mV, ge ve gi'nin zarı çektiği voltajlar\n"
              "  dge, dgi           : birimsiz, ge ve gi'nin her adımda azalan payı\n"
              "                       (ConductanceLIF.decay ms'den hesaplar)")

    @staticmethod
    def _ms_to_steps(name, value_ms, dt):
        """Nöron başına ms değerlerini Lava adımına çevirir.

        Adım 3: nöron yalnızca adım sayar, ms bilmez. dt'yi tahmin etmiyoruz,
        tam adıma denk gelmeyen süreyi de sessizce yuvarlamıyoruz.
        """
        if not np.any(value_ms):
            return np.zeros(value_ms.shape, dtype=int)
        if np.any(value_ms < 0):
            raise ValueError(f"{name}: süre negatif olamaz.")
        if dt is None or dt <= 0:
            raise ValueError(
                f"{name}: ms'yi adıma çevirmek için dt gerekiyor, örneğin dt=0.5.")
        steps = np.rint(value_ms / dt)
        if not np.allclose(steps * dt, value_ms):
            raise ValueError(f"{name}: süre dt={dt} ms'nin tam katı olmalı.")
        return steps.astype(int)

    @staticmethod
    def _per_neuron(name, value, shape):
        """Tek sayıyı bütün nöronlara yayar, listeyi olduğu gibi alır.

        Adım 2: listenin boyu nöron sayısını tutmazsa hemen hata verir. Yoksa
        yanlış ağ sessizce çalışır ve nedeni sonradan zor bulunur.
        """
        value = np.asarray(value, dtype=float)
        if value.ndim == 0:
            return np.full(shape, value)
        if value.shape != tuple(shape):
            raise ValueError(
                f"{name}: tek sayı ya da {tuple(shape)} boyutunda liste "
                f"bekleniyordu, {value.shape} boyutunda liste geldi.")
        return value


@implements(proc=ConductanceLIF, protocol=LoihiProtocol)
@requires(CPU)
@tag("floating_pt")
class PyConductanceLIF(AbstractPyLifModelFloat):
    s_out: PyOutPort = LavaPyType(PyOutPort.VEC_DENSE, float)
    vth: np.ndarray = LavaPyType(np.ndarray, float)
    v_rest: np.ndarray = LavaPyType(np.ndarray, float)
    v_reset: np.ndarray = LavaPyType(np.ndarray, float)
    refractory_steps: np.ndarray = LavaPyType(np.ndarray, int)
    refractory_left: np.ndarray = LavaPyType(np.ndarray, int)
    interval_steps: np.ndarray = LavaPyType(np.ndarray, int)
    interval_left: np.ndarray = LavaPyType(np.ndarray, int)
    ge_in: PyInPort = LavaPyType(PyInPort.VEC_DENSE, float)
    ge: np.ndarray = LavaPyType(np.ndarray, float)
    e_exc: np.ndarray = LavaPyType(np.ndarray, float)
    dge: np.ndarray = LavaPyType(np.ndarray, float)
    gi_in: PyInPort = LavaPyType(PyInPort.VEC_DENSE, float)
    gi: np.ndarray = LavaPyType(np.ndarray, float)
    e_inh: np.ndarray = LavaPyType(np.ndarray, float)
    dgi: np.ndarray = LavaPyType(np.ndarray, float)

    def run_spk(self):
        """Bir zaman adımı. Sıra burada, ayrıntılar metotlarda.

        Adım 0.5: sıra kuruldu.
        Adım 5  : ge_in kapısı okunuyor. Bağlı değilse hep 0 gelir.
        Adım 6  : gi_in kapısı da okunuyor.
        """
        a_in = self.a_in.recv()
        ge_in = self.ge_in.recv()
        gi_in = self.gi_in.recv()
        self.receive_input(a_in, ge_in, gi_in)
        active = self.not_refractory()
        self.update_membrane(active)
        self.decay_conductances()
        spikes = self.spiking_activation(active)
        self.reset_voltage(spikes)
        self.start_timers(spikes)
        self.update_threshold(spikes)
        self.s_out.send(spikes)

    # ---- Çalışan metotlar ----

    def receive_input(self, a_in, ge_in, gi_in):
        """Bana ne geldi? Girişi akıma ve iletkenliğe ekler.

        Adım 0.5: saf LIF'in akım hesabı.
        Adım 5  : ge_in'den gelen ge'yi artırıyor. Akım kısmı değişmedi.
        Adım 6  : gi_in'den gelen gi'yi artırıyor.
        """
        self.u[:] = self.u * (1 - self.du) + a_in
        self.ge[:] += ge_in
        self.gi[:] += gi_in

    def update_membrane(self, active):
        """Zarım şimdi kaç? Zar hedefe doğru gider, sonra akım eklenir.

        Adım 0.5: saf LIF, zar 0'a sızıyordu.
        Adım 1  : zar v_rest'e sızıyor. E için -65, I için -60 mV gerekiyor.
        Adım 5  : hedef artık v_rest ile e_exc'in ge'ye göre ortalaması. ge
                  büyüdükçe hedef e_exc'e yaklaşır ve zar oraya hızlanır, ama
                  onu geçemez. ge = 0 iken formül adım 1'dekine iner.
        Adım 6  : hedefe gi ile e_inh de katılıyor. Hangi iletkenlik büyükse
                  zar onun voltajına yaklaşır.
        """
        total = 1 + self.ge + self.gi
        target = (self.v_rest + self.ge * self.e_exc
                  + self.gi * self.e_inh) / total
        v_new = (target + (self.v - target) * (1 - self.dv) ** total
                 + self.u + self.bias_mant)
        self.v[active] = v_new[active]

    def spiking_activation(self, active):
        """Eşiği geçtim mi? Spike atan nöronları döndürür.

        Adım 0.5: saf LIF, bütün nöronlar için tek eşik.
        Adım 2  : kod aynı, ama vth artık nöron başına. Her nöron kendi
                  eşiğiyle karşılaştırılıyor.
        Adım 3  : donmuş nöron ateşleyemez. Eşik reset'ten düşük verilirse
                  nöron donukken her adımda ateşlerdi.
        Adım 4  : son spike'ının üstünden min_interval geçmeyen nöron
                  ateşleyemez. Zarı eşiğin üstünde bekleyebilir, kilit
                  açıldığı adımda yeni giriş gelmese de ateşler.
        """
        # Önce azalt, sonra bak: kilit 100 adımsa nöron tam 100. adımda
        # ateşleyebilir. Refrakterde ise 10 adım donar, 11.'de çalışır.
        self.interval_left[self.interval_left > 0] -= 1
        unlocked = self.interval_left == 0
        return active & unlocked & (self.v > self.vth)

    def reset_voltage(self, spikes):
        """Ateşledim, nereye döneyim? Spike atanın zarı v_reset olur.

        Adım 0.5: saf LIF, zar 0'a dönüyordu.
        Adım 1  : zar v_reset'e dönüyor. I nöronunda reset (-45) ile
                  dinlenme (-60) farklı olduğu için ayrı bir değer gerekti.
        """
        self.v[spikes] = self.v_reset

    def not_refractory(self):
        """Dinlenmede miyim? Zarı güncellenecek nöronları döndürür.

        Adım 0.5: etkisizdi, bütün nöronlar aktifti.
        Adım 3  : kalan donma adımı 0 olanlar aktif, ötekilerin kalanı 1 azalır.
                  Yalnızca zar donar, nöron girişi almaya devam eder.
        """
        active = self.refractory_left == 0
        self.refractory_left[~active] -= 1
        return active

    def start_timers(self, spikes):
        """Ne zaman ateşledim? Spike atanların sayaçlarını başlatır.

        Adım 0.5: boştu.
        Adım 3  : donma sayacı başlıyor. Spike'ın atıldığı adım sayılmaz,
                  zar ondan SONRAKİ refractory_steps adım boyunca donar.
        Adım 4  : ateşleme kilidinin sayacı da burada başlıyor.
        """
        self.refractory_left[spikes] = self.refractory_steps[spikes]
        self.interval_left[spikes] = self.interval_steps[spikes]

    def decay_conductances(self):
        """Önceki girişten ne kaldı? İletkenlikler azalır.

        Adım 0.5: boştu.
        Adım 5  : ge her adımda dge kadar azalıyor. Zar güncellendikten sonra
                  çalışır, sıra Brian2'dekiyle aynıdır. Donukken de sürer.
        Adım 6  : gi de her adımda dgi kadar azalıyor.
        """
        self.ge[:] *= 1 - self.dge
        self.gi[:] *= 1 - self.dgi

    # ---- Henüz boş metotlar ----

    def update_threshold(self, spikes):
        """Eşiğim değişmeli mi?

        Adım 0.5: boş. Testte eşik sabit olduğu için boş kalacak.
        İleride : eğitimde theta burada artıp azalacak.
        """
        pass
