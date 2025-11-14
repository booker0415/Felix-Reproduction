# How Install one-shot-tuner on your own devcie
## 1. Download the one-shot-tuner source files from GitHub.
`git clone --recursive https://github.com/ryujaehun/one-shot-tuner.git ost`

## 2. Building with a Conda Environment to install the these minimal pre-requisites

Updated `build-environment.yaml`

```yaml
name: felix
dependencies:
  - python==3.8.0
  # other existing dependencies...
```
Building with a Conda Environment 
```
conda env create --file conda/build-environment.yaml
conda activate tvm-build
```

## 3. Build TVM
Edit build/config.cmake to customize the compilation options (`set(USE_LLVM ON), set(USE_CUDA ON), set(USE_PROFILER ON) and set(USE_GRAPH_EXECUTOR ON)`)
```
mkdir build
cp cmake/config.cmake build
```

```
cd build
cmake ..
make -j4
```

## 4. set the environment variable
```
export TVM_HOME=/path/to/one-shot-tuner
export PYTHONPATH=$TVM_HOME/python:${PYTHONPATH}
```

## 5. Python dependencies
```
pip3 install tornado psutil xgboost cloudpickle decorator pytest
pip3 install  -r requirements.txt
```

## 6. Data preprocessing
```
python3 tenset_patch_dataset.py 
```

## 7. Data sampling
```
python train_cost_model.py felix_dataset -l ./measure_records/*.json -o ./felix_dataset.pkl --tasks-out ./felix_tasks.pkl
```

## 8. Training a cost model
```
python train_cost_model.py train_mlp -d ./felix_dataset.pkl --train-ratio 0.9 --loss-f log_mse --use-flops
```

## 9. Evaluating and collecting results
```
python felix_tune_network.py resnet50 1
```