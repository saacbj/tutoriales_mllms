#!/bin/bash

# Nombre del trabajo
#SBATCH --job-name=prueba

# Partición y número de núcleos 
# (C0 : 32, C1Mitad1 : 12, GPU : 24)
#SBATCH --partition=GPU
#SBATCH --cpus-per-task=24

# Número de tareas (puedes mantener 1 si no usas paralelización)
#SBATCH --ntasks=1

# Memoria máxima a utilizar
#SBATCH --mem=0

# Tiempo máximo de ejecución
#SBATCH --time=0

#SBATCH --output=/home/est_posgrado_isaac.barron/tutorial_mllms/%x
#SBATCH --error=/home/est_posgrado_isaac.barron/tutorial_mllms/%x

# ----- ----- ----- ----- -----
set -e

cd /home/est_posgrado_isaac.barron/tutorial_mllms

uv run /home/est_posgrado_isaac.barron/tutorial_mllms/main.py

echo "***** TERMINADO *****"