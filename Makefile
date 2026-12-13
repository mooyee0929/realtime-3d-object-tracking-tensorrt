# Reproduce everything: `make bench` (submits the CPU and GPU halves to Slurm and waits).
# KITTI (needs KITTI_ROOT, see data/README.md): `make kitti` = fine-tune, eval, LiDAR study.
# Without Slurm: `make bench-local` on a machine with an NVIDIA GPU, TensorRT 8.6 and CUDA 11.8.
SLURM_ACCOUNT ?= cse595f26_class
PY ?= $(HOME)/venvs/cv/bin/python
JOBS ?= 2

.PHONY: build test test-slow bench bench-cpu bench-gpu bench-local tables sim clean \
	kitti kitti-train kitti-eval kitti-lidar

build:
	bash -c 'source scripts/env_greatlakes.sh && cmake -S . -B build -DRT3D_WITH_ORT=ON -DORT_LIB="$$ORT_LIB" && cmake --build build -j $(JOBS)'

test: build
	cd build && ctest --output-on-failure
	$(PY) -m pytest -q -m "not slow" tests

test-slow:
	$(PY) -m pytest -q tests

bench-cpu:
	mkdir -p results/logs
	sbatch --wait -A $(SLURM_ACCOUNT) slurm/cpu_bench.sbatch

bench-gpu:
	mkdir -p results/logs
	sbatch --wait -A $(SLURM_ACCOUNT) slurm/gpu_bench.sbatch

bench: bench-cpu bench-gpu tables

bench-local:
	bash scripts/cpu_pipeline.sh
	bash scripts/gpu_pipeline.sh

kitti-train:
	mkdir -p results/logs
	sbatch --wait -A $(SLURM_ACCOUNT) slurm/kitti_train.sbatch

kitti-eval:
	mkdir -p results/logs
	sbatch --wait -A $(SLURM_ACCOUNT) slurm/kitti_eval.sbatch

kitti-lidar:
	mkdir -p results/logs
	sbatch --wait -A $(SLURM_ACCOUNT) slurm/kitti_lidar.sbatch

kitti: kitti-train kitti-eval kitti-lidar tables

sim: build
	./build/sim_eval --seeds 5 --frames 300 --out results/tracking_sim.json
	$(PY) scripts/render_tables.py

tables:
	$(PY) scripts/render_tables.py

clean:
	rm -rf build build-cpu build-gpu build-kitti build-lidar
