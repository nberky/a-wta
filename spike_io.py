"""Ağ ile Python arasında hızlı spike alışverişi.

Neden gerekli: Lava bir değişkeni geri verirken sayıları tek tek gönderir. 1000
nöron x 999 adımlık bir kaydı okumak yarım dakika sürüyordu, ağın kendisi ise
bir iki saniye. Burada iki taraf aynı dosyaya bakar (np.memmap): biz girişi
yazarız, ağ okur; ağ kendi spike'larını yazar, biz okuruz.

Yalnızca bilgisayardaki simülasyon içindir, ağın davranışını etkilemez.

Ağ adım 3: eklendi.
"""
import numpy as np

from lava.magma.core.decorator import implements, requires, tag
from lava.magma.core.model.py.model import PyLoihiProcessModel
from lava.magma.core.model.py.ports import PyInPort, PyOutPort
from lava.magma.core.model.py.type import LavaPyType
from lava.magma.core.process.ports.ports import InPort, OutPort
from lava.magma.core.process.process import AbstractProcess
from lava.magma.core.resources import CPU
from lava.magma.core.sync.protocols.loihi_protocol import LoihiProtocol


def shared_table(path, steps, n):
    """(adım, nöron) boyutunda, içi sıfır dolu yeni bir ortak tablo açar."""
    return np.memmap(path, dtype=np.uint8, mode="w+", shape=(steps, n))


class SpikePlayer(AbstractProcess):
    """Ortak tablonun sıradaki satırını spike olarak gönderir."""

    def __init__(self, path, steps, n):
        super().__init__(path=path, steps=steps, n=n)
        self.s_out = OutPort(shape=(n,))


class SpikeRecorder(AbstractProcess):
    """Gelen spike'ları ortak tablonun sıradaki satırına yazar."""

    def __init__(self, path, steps, n):
        super().__init__(path=path, steps=steps, n=n)
        self.a_in = InPort(shape=(n,))


class _SharedTableModel(PyLoihiProcessModel):
    def __init__(self, proc_params):
        super().__init__(proc_params)
        self.steps = proc_params["steps"]
        self.table = np.memmap(proc_params["path"], dtype=np.uint8, mode="r+",
                               shape=(self.steps, proc_params["n"]))

    def row(self):
        """Şu anki adımın satırı. Tablo dolunca başa döner: her sunum bir tur."""
        return (self.time_step - 1) % self.steps


@implements(proc=SpikePlayer, protocol=LoihiProtocol)
@requires(CPU)
@tag("floating_pt")
class PySpikePlayer(_SharedTableModel):
    s_out: PyOutPort = LavaPyType(PyOutPort.VEC_DENSE, float)

    def run_spk(self):
        self.s_out.send(self.table[self.row()].astype(float))


@implements(proc=SpikeRecorder, protocol=LoihiProtocol)
@requires(CPU)
@tag("floating_pt")
class PySpikeRecorder(_SharedTableModel):
    a_in: PyInPort = LavaPyType(PyInPort.VEC_DENSE, float)

    def run_spk(self):
        self.table[self.row()] = self.a_in.recv() > 0
