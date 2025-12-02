# 🌐 wiki-ml-autoscale

A lightweight, end-to-end MLOps project that forecasts Wikipedia pageviews using a retrainable ML pipeline running entirely on Kubernetes.

This project demonstrates how to build a compact but realistic production workflow:

* Train a time-series model
* Serve predictions with FastAPI
* Deploy to Kubernetes
* Autoscale based on CPU load
* Store models using PersistentVolumes
* Retrain automatically with CronJobs
* Promote new models only if performance improves

It’s simple, clean, and great for learning modern MLOps.

---

## 🚀 Features

### 🔹 FastAPI Inference Service

* Predicts next‑hour Wikipedia pageviews
* Python 3.12 + FastAPI
* Packaged using UV for small images

### 🔹 Time-Series Forecasting (AR Model)

* Uses hourly Wikipedia pageview data
* AutoRegressive forecasting
* Includes proper evaluation + MAE metrics

### 🔹 Kubernetes-Native Design

* Deployment + Service
* Horizontal Pod Autoscaler (HPA)
* ConfigMap support
* PersistentVolumeClaim for storing models
* Nightly retraining using CronJob

### 🔹 Self‑Improving Model

* Retrains daily
* Compares MAE against the current model
* Promotes new model only if it's better
* Cleans old versions automatically

---

## 🏗️ Architecture Overview

```
              ┌──────────────────────────┐
              │ FastAPI Inference Pod    │
              │  /predict endpoint       │
              └───────────┬──────────────┘
                          │
                          ▼
               Persistent Volume (PVC)
            stores:
            - current_model.joblib
            - current_metrics.json
            - historical versions
                          ▲
                          │
              ┌───────────┴─────────────┐
              │ Nightly CronJob         │
              │ retrain → evaluate →    │
              │ promote(best model)     │
              └──────────────────────────┘
```

---

## 🧱 Tech Stack

* **Python 3.12**
* **FastAPI**
* **Pandas / Statsmodels**
* **Docker**
* **Kubernetes (kind)**
* **HPA (Horizontal Pod Autoscaler)**
* **PVC for model storage**
* **CronJobs for automation**
* **uv (Astral) for Python dependency management**

---

## 📂 Project Structure

```
wikiml-autoscale/
├── src/
│   ├── app.py
│   ├── train.py
│   ├── retrain.py
│   ├── promote.py
│   ├── preprocess.py
│   ├── evaluate.py
│   └── fetch_daily.py
├── k8s/
│   ├── deployment.yaml
│   ├── service.yaml
│   ├── hpa.yaml
│   ├── pvc.yaml
│   ├── configmap.yaml
│   └── retrain-cronjob.yaml
├── Dockerfile.serve
├── Dockerfile.train
├── pyproject.toml
└── uv.lock
```

Artifacts such as model files and datasets are intentionally excluded using `.gitignore`.

---

## 🐳 Running Locally (Docker)

Build API image:

```sh
docker build -t wiki-serve:latest -f Dockerfile.serve .
```

Run API:

```sh
docker run --rm -p 5050:5000 wiki-serve:latest
```

Hit prediction endpoint:

```sh
curl http://localhost:5050/predict
```

---

## ☸️ Deploying to Kubernetes (kind)

Create cluster:

```sh
kind create cluster --name wiki-cluster
```

Load Docker image:

```sh
kind load docker-image wiki-serve:latest --name wiki-cluster
```

Apply manifests:

```sh
kubectl apply -f k8s/
```

Test:

```sh
curl http://<node-ip>:30050/predict
```

---

## 🔁 Automatic Retraining

The model retrains every night at midnight UTC:

```yaml
schedule: "0 0 * * *"
```

During each run:

1. Load latest dataset
2. Retrain AR model
3. Evaluate MAE
4. Promote new model if MAE improves
5. Save new version to PVC
6. Clean up older versions

This makes the system fully self‑improving.

---

## 📦 Model Promotion Logic

`promote.py` promotes a model only if:

```
new_mae < old_mae × 0.99
```

This ensures only strictly better models replace the production one.

---

## 🔮 Future Improvements

* Prometheus + Grafana monitoring
* Data freshness alerts
* Drift detection
* Canary model rollout
* Deployment to GKE/EKS/DigitalOcean

---

## 📄 License

MIT — free to use, modify, and explore.

