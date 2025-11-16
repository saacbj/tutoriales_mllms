import json
import logging as log  # logging
import torch
import pickle
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import GPUMonitor

CURR_DIR = Path(__file__).parent

# ***** Logging *****

# Formato del logging
log.basicConfig(
  filename=(CURR_DIR / "my_log").with_suffix(".log"),
  filemode="w",
  format="%(asctime)s - %(message)s",
  level=log.INFO,
  datefmt="%Y %m %d %H:%M:%S"
)

# Mensaje inicial
log.info(f"Hola desde el log :))))")

# ***** Tarea principal *****

monitor_0 = GPUMonitor(gpu_index=0)
monitor_1 = GPUMonitor(gpu_index=1)
monitor_0.start()
monitor_1.start()

model_id = "/home/est_posgrado_isaac.barron/_hf_models/Llama-3.2-3B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(
  model_id,
  local_files_only=True
)
model = AutoModelForCausalLM.from_pretrained(
  model_id,
  local_files_only=True,
  dtype=torch.bfloat16,
  device_map="auto"
)
log.info(f"💬 Modelo cargado correctamente")

# Cargamos los datos
data_path = Path("data.json")

data = []
with open(data_path, "r") as f:
  content = json.load(f)
data = [
  {"id": el[0], "conversation": el[1:]}
  for el in content[:5]
]
del content
log.info(f"💬 Datos cargados correctamente")

responses = []

with torch.no_grad():
  # ['a', 'b', 'c'] -> [(1, 'a'), (2, 'b'), (3, 'c')]
  for id, el in enumerate(data, start=1):
    input = tokenizer.apply_chat_template(
      el['conversation'],
      return_tensors="pt"
    ).to(model.device)

    output = model.generate(input, max_new_tokens=250)

    el.update(generation=tokenizer.decode(output[0]))

    responses.append(el)

    # Guardamos resultado por resultado
    with open("results.jsonl", "w") as f:
      for line in responses:
        json.dump(line, f, ensure_ascii=False)
        f.write("\n")

    log.info(f"💬 {id}/{len(data)} ejemplos procesados :))")

monitor_0.stop()
monitor_1.stop()
monitors = [
  (monitor_0.gpu_index, monitor_0.log),
  (monitor_1.gpu_index, monitor_1.log)
]

with open((CURR_DIR / "monitor_gpu").with_suffix(".pkl"), "bw") as f:
  pickle.dump(monitors, f)

log.info("🟢 Experimento terminado")
