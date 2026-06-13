# 🎓 Smart Study Video Recommender

A personalized YouTube video recommendation engine that uses rule-based and machine learning models to help students discover the best study material.

## 🚀 Features
- **Smart Search:** Fetches and ranks videos based on user relevance.
- **Personalization:** Tailors results based on video length, difficulty, and language.
- **ML Integration:** Supports both rule-based ranking and ML-based ranking using `scikit-learn`.
- **Interaction Logging:** Tracks user watch time and clicks, storing data in **MongoDB** to train future models.

## 🛠 Tech Stack
- **Python:** Core application logic.
- **MongoDB:** Database for caching metadata and storing user interactions.
- **YouTube Data API v3:** Real-time video fetching.
- **scikit-learn:** ML model training for personalized ranking.

## ⚙️ How to Run
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Create a `.env` file and add your `YOUTUBE_API_KEY`.
4. Run the app: `python app.py`