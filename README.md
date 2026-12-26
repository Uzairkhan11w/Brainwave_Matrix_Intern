# 🌐 Brainwave Matrix Intern Projects

Welcome to my internship project repository at **Brainwave Matrix Solutions**. This repository showcases the hands-on projects I developed during my Data Science Internship, covering end-to-end pipelines, model building, and deployment-ready structures.

---

## 📁 Project Structure

```
Brainwave_Matrix_Intern/
│
├── task1/       # Retail sales analytics, forecasting pipeline & static web app
├── Task2/       # Climate change sentiment analysis v2 + Cloudflare Pages web app
└── README.md    # Main overview (this file)
```

---

## 📌 Tasks Overview

### 🔹 [Task 1: Retail Sales & Shelf Analytics](./task1)

* Sales performance, pricing-tier analysis, and demand forecasting across **14,204** retail records (`8,523` train / `5,681` holdout), `10` outlets, and `1,559` products.
* Reproducible Python pipeline with 5-fold CV benchmarking (`Ridge (Outlet × MRP)` `R² = 0.603`, `RMSE = 1,075.2`), SHAP feature attribution, and an automated 4-page PDF report.
* Interactive static web app in [`task1/web/`](./task1/web) with store comparison, catalog filtering, live sales estimator, and client-side batch CSV forecasting.

> 📄 Read the full documentation [here](./task1/README.md)

---

### 🔹 [Task 2: Climate Change Sentiment Analysis](./Task2)

* 4-class sentiment classification across 43,943 climate change tweets (2015–2018).
* Reproducible Python pipeline with portable model exports (`linear_tfidf.json`, `xgb_model.ubj`, `lgbm_model.txt`), GPU fine-tuning script, and test suite.
* Interactive static web app in [`Task2/web/`](./Task2/web) hosted on Cloudflare Pages.

[![Live Demo](https://img.shields.io/badge/Live_Demo-brainwave--matrix--intern.pages.dev-16a34a?style=flat-square&labelColor=052e16&logo=cloudflarepages&logoColor=white)](https://brainwave-matrix-intern.pages.dev/)

> 📄 Read the full documentation [here](./Task2/readme.md)

---

## 🙋‍♂️ Author

**Uzair Javid Khan**
* Data Science Intern at Brainwave Matrix Solutions
* B.Sc. (Hons./Research) in Statistics
* Abdul Ahad Azad Memorial Dergree College, Bemina
* Cluster University Srinagar

👤 [Connect on LinkedIn](https://www.linkedin.com/in/uzairkhan11w/)

---

## 🤝 Contributions & Acknowledgments

Special thanks to my mentors at **Brainwave Matrix Solutions** for their guidance.
Pull requests are welcome if you’d like to collaborate!
