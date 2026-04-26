# Deployment Guide

## Local Development

```bash
pip install -r requirements.txt
python scripts/run_training.py
uvicorn backend.api.main:app --reload --host 0.0.0.0 --port 8000
```

## Docker (Single Container)

```bash
# Build
docker build -t realestate-api:latest .

# Train model first (outside container)
python scripts/run_training.py

# Run
docker run -p 8000:8000 \
  -v $(pwd)/backend/models:/app/backend/models \
  -v $(pwd)/data:/app/data \
  realestate-api:latest
```

## Docker Compose (API + Dashboard)

```bash
# Train first
python scripts/run_training.py

# Start both services
docker-compose up --build -d

# Check logs
docker-compose logs -f api
docker-compose logs -f dashboard

# Stop
docker-compose down
```

Services:
- API: http://localhost:8000/docs
- Dashboard: http://localhost:8501

## Scaling

```bash
# Run 3 API replicas
docker-compose up --scale api=3 -d
```

## Cloud Deployment (AWS EC2 Example)

```bash
# On EC2 instance
sudo apt update && sudo apt install -y docker.io docker-compose git
git clone <your-repo>
cd realestate-capstone
pip3 install -r requirements.txt
python3 scripts/run_training.py
docker-compose up -d
```

Open port 8000 in EC2 security group. Access at: `http://<ec2-public-ip>:8000/docs`

## Kubernetes (Basic)

```yaml
# infrastructure/kubernetes/deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: realestate-api
spec:
  replicas: 3
  selector:
    matchLabels:
      app: realestate-api
  template:
    metadata:
      labels:
        app: realestate-api
    spec:
      containers:
      - name: api
        image: realestate-api:latest
        ports:
        - containerPort: 8000
        env:
        - name: MODEL_PATH
          value: "backend/models/production_model.pkl"
---
apiVersion: v1
kind: Service
metadata:
  name: realestate-api-service
spec:
  selector:
    app: realestate-api
  ports:
  - port: 80
    targetPort: 8000
  type: LoadBalancer
```

```bash
kubectl apply -f infrastructure/kubernetes/deployment.yaml
kubectl get pods
kubectl get service realestate-api-service
```
