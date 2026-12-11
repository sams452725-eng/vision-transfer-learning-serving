# 전이학습 이미지 분류 + 경량화/서빙 파이프라인

> Keras Applications 5종 백본을 **동결 전략 3가지(frozen / partial / full)** 로 비교하는 벤치마크부터
> Grad-CAM 해석, **ONNX / TFLite 변환, 런타임별 지연시간 측정, FastAPI + Docker 서빙, GitHub Actions CI** 까지
> "학습 → 평가 → 경량화 → 배포"를 한 레포에서 재현할 수 있도록 만든 비전 파이프라인입니다.

![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX_Runtime-005CED?logo=onnx&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/CI-GitHub_Actions-2088FF?logo=githubactions&logoColor=white)

---

## 1. 배경

Keras로 CNN과 VGG16 전이학습(부분 동결), `ImageDataGenerator` 증강, npy 캐싱(cat/dog, horse/human, rock-paper-scissors, men/women 데이터)을 공부하며
매번 스크립트를 복사해 실험하다 보니 **실험 조건 비교가 어렵고, 학습된 모델을 실제로 서비스할 방법이 없다**는 한계를 느꼈습니다.
이를 해결하기 위해 실험을 YAML 설정 기반으로 표준화하고, 결과를 리더보드로 자동 집계하며, 최종 모델을 경량화해 API로 배포하는 파이프라인으로 재구성했습니다.

## 2. 아키텍처

```mermaid
flowchart LR
    subgraph Train[학습 / 실험]
      D[(Folder Dataset<br/>class/*.jpg)] --> P[tf.data<br/>+ Keras 증강 레이어]
      P --> M[Backbone x 5<br/>VGG16 · ResNet50 · MobileNetV3<br/>EfficientNetB0 · ConvNeXt-T]
      M --> F{Freeze mode<br/>frozen / partial / full}
      F --> E[평가: Acc · Macro-F1<br/>Confusion Matrix · Report]
      E --> L[(leaderboard.csv)]
      E --> G[Grad-CAM]
    end
    subgraph Optimize[경량화]
      L --> X1[ONNX tf2onnx]
      L --> X2[TFLite FP32/FP16]
      X1 & X2 --> B[Latency Benchmark<br/>TF vs ORT vs TFLite]
    end
    subgraph Serve[서빙]
      X1 --> API[FastAPI /predict<br/>ONNX Runtime]
      API --> DK[Docker Image]
      CI[GitHub Actions<br/>ruff · pytest · docker build] --> DK
    end
```

## 3. 주요 구현 내용

| 영역 | 파일 | 내용 |
|---|---|---|
| 설정 | `src/vtl/config.py`, `configs/*.yaml` | dataclass 기반 타입 있는 YAML 설정 (데이터셋별 실험 재현) |
| 데이터 | `src/vtl/data.py` | `image_dataset_from_directory` + cache/prefetch, Keras 증강 레이어(Flip/Rotation/Zoom/Translation/Contrast), **역빈도 class weight** |
| 모델 | `src/vtl/models.py` | 5개 백본, 전처리를 그래프 안에 포함(서빙 시 전처리 불일치 방지), **frozen / partial(상위 N%) / full** 동결 전략, Fine-tuning 시 BatchNorm은 항상 동결 |
| 학습 | `src/vtl/train.py` | 2-stage 학습(Head 학습 → 저 LR Fine-tuning), EarlyStopping·ReduceLROnPlateau·ModelCheckpoint·TensorBoard, 결과 리더보드 CSV 자동 생성 |
| 평가 | `src/vtl/evaluate.py` | Accuracy, Macro-F1, classification report, confusion matrix 시각화 |
| 해석 | `src/vtl/gradcam.py` | `tf.GradientTape` 기반 Grad-CAM 직접 구현 |
| 경량화 | `src/vtl/export.py` | 증강 레이어 제거 후 ONNX(opset 17) / TFLite(FP16) 변환 |
| 벤치마크 | `scripts/benchmark_latency.py` | Keras vs ONNX Runtime vs TFLite: mean·p50·p95 latency, throughput |
| 서빙 | `serving/app.py` | FastAPI `/predict`(이미지 업로드, top-k), `/health`, 입력 검증(타입/크기), Pydantic 응답 스키마 |
| 배포 | `Dockerfile`, `.github/workflows/ci.yml` | 서빙 전용 경량 이미지(TF 미포함), CI에서 ruff + pytest + docker build |
| 테스트 | `tests/` | Fake predictor로 API 단위 테스트(top-k 정렬, 415 에러, 전처리 shape), class weight 검증 |

## 4. 실행 방법

```bash
pip install -r requirements.txt

# (선택) 폴더 데이터셋을 npy로 캐싱
python scripts/prepare_npy_cache.py --root data/cat_dog --size 224

# 1) 백본 x 동결전략 벤치마크
PYTHONPATH=src python -m vtl.train --config configs/cat_dog.yaml
PYTHONPATH=src python -m vtl.train --config configs/rps.yaml --backbones mobilenetv3 --modes partial

# 2) Grad-CAM
PYTHONPATH=src python -m vtl.gradcam --model runs/cat_dog/efficientnetb0_partial/final.keras --image sample.jpg

# 3) 변환 + 지연시간 측정
PYTHONPATH=src python -m vtl.export --model runs/cat_dog/efficientnetb0_partial/final.keras --out exported --fp16
python scripts/benchmark_latency.py --keras runs/cat_dog/efficientnetb0_partial/final.keras \
       --onnx exported/model.onnx --tflite exported/model_fp16.tflite --batch 1

# 4) 서빙
uvicorn serving.app:app --reload
curl -F "file=@sample.jpg" "http://localhost:8000/predict?k=2"

# 5) Docker
docker build -t vtl-serving . && docker run -p 8000:8000 vtl-serving
```

## 5. 실험 결과 (템플릿)

> 수치는 **직접 실행 후 기록**합니다. (임의의 수치를 적지 않습니다)

**(1) cat/dog – 백본 x 동결 전략**

| Backbone | Mode | Trainable Params | Val Acc | Macro-F1 | 학습 시간 |
|---|---|---|---|---|---|
| VGG16 | frozen / partial / full | 직접 실행 후 기록 | 직접 실행 후 기록 | 직접 실행 후 기록 | 직접 실행 후 기록 |
| ResNet50 | 〃 | 직접 실행 후 기록 | 직접 실행 후 기록 | 직접 실행 후 기록 | 직접 실행 후 기록 |
| MobileNetV3-S | 〃 | 직접 실행 후 기록 | 직접 실행 후 기록 | 직접 실행 후 기록 | 직접 실행 후 기록 |
| EfficientNetB0 | 〃 | 직접 실행 후 기록 | 직접 실행 후 기록 | 직접 실행 후 기록 | 직접 실행 후 기록 |
| ConvNeXt-T | 〃 | 직접 실행 후 기록 | 직접 실행 후 기록 | 직접 실행 후 기록 | 직접 실행 후 기록 |

**(2) men/women – class weight 적용 전/후 Macro-F1**: 직접 실행 후 기록

**(3) 런타임별 CPU 지연시간 (batch=1, 224x224)**

| Runtime | mean (ms) | p95 (ms) | img/s | 모델 크기 |
|---|---|---|---|---|
| Keras (TF) | 직접 실행 후 기록 | 직접 실행 후 기록 | 직접 실행 후 기록 | 직접 실행 후 기록 |
| ONNX Runtime | 직접 실행 후 기록 | 직접 실행 후 기록 | 직접 실행 후 기록 | 직접 실행 후 기록 |
| TFLite FP16 | 직접 실행 후 기록 | 직접 실행 후 기록 | 직접 실행 후 기록 | 직접 실행 후 기록 |

## 6. 설계 시 고민한 점

- **전처리 위치**: 백본마다 `preprocess_input`이 달라 서빙 시 불일치가 생기기 쉬움 → 전처리를 모델 그래프 내부 `Lambda` 레이어로 포함하고, 서버는 resize만 수행
- **BatchNorm 동결**: 소규모 배치로 Fine-tuning 시 BN 통계가 깨져 성능이 급락 → partial/full 모드에서도 BN은 inference 모드 유지
- **서빙 이미지 경량화**: 학습용 TF 의존성을 서빙 이미지에서 제외하고 ONNX Runtime만 포함(`requirements-serving.txt`)
- **테스트 가능성**: 모델 파일 없이도 API를 테스트할 수 있도록 predictor를 주입 가능한 구조로 분리

## 관련 레포
- [resnet-tensorflow-implementation](https://github.com/sams452725-eng/resnet-tensorflow-implementation) – ResNet 논문 구현 (TensorFlow)
- [vit-paper-implementation](https://github.com/sams452725-eng/vit-paper-implementation) – ViT 논문 구현 (PyTorch)

## References
- Selvaraju et al., *Grad-CAM*, ICCV 2017
- Tan & Le, *EfficientNet*, ICML 2019 / Howard et al., *Searching for MobileNetV3*, ICCV 2019 / Liu et al., *A ConvNet for the 2020s*, CVPR 2022
- Yosinski et al., *How transferable are features in deep neural networks?*, NeurIPS 2014
