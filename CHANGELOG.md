# Changelog

## [1.0.0] - 2024-01-15

### Added
- Initial production release
- XGBoost, Random Forest, Gradient Boosting model comparison pipeline
- Feature engineering: price_per_sqft_proxy, is_new, age_bucket
- FastAPI backend with 7 endpoints including batch prediction
- Streamlit BI dashboard with prediction UI and analytics
- In-process metrics tracker (latency, error rate, location distribution)
- Docker + Docker Compose deployment
- GitHub Actions CI/CD pipeline
- 24-test pytest suite covering preprocessing, API, metrics, and data generation
- Synthetic dataset generators for house prices and supermarket sales
- Prometheus monitoring config

### Models
- Best model auto-selected by test R² score at training time
- Confidence interval: ±10% of predicted price
- Supports 7 Mumbai localities

## [0.1.0] - Initial development

- Project scaffolding and architecture design
