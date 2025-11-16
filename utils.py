import pynvml
import time
import threading


class GPUMonitor:
  def __init__(self, gpu_index=0, interval=1.0):
    self.gpu_index = gpu_index
    self.interval = interval
    self.log = []
    self._running = False
    self._thread = None

  def _collect(self):
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
    while self._running:
      meminfo = pynvml.nvmlDeviceGetMemoryInfo(handle)
      util = pynvml.nvmlDeviceGetUtilizationRates(handle)
      self.log.append({
          "time": time.time(),
          "gpu_util": util.gpu,
          "mem_util": util.memory,
          "vram_used_MB": meminfo.used / (1024**2),
          "vram_total_MB": meminfo.total / (1024**2)
      })
      time.sleep(self.interval)
    pynvml.nvmlShutdown()

  def start(self):
    self._running = True
    self._thread = threading.Thread(target=self._collect)
    self._thread.start()

  def stop(self):
    self._running = False
    if self._thread is not None:
      self._thread.join()
